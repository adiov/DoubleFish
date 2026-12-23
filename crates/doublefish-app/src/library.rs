//! Port of `src/DoubleFish.App/FolderClips.cs`, `MainWindow.Folder.cs` and the thumbnail part of
//! `MainWindow.Library.cs`: the clips of the Media panel, its two filters, opening files and
//! folders, and the background reads behind it (the folder, the recorded lens layouts, the
//! thumbnails). The drawing code is in `library_ui.rs`.
//!
//! The C# watches the folder with a `FileSystemWatcher`. Here a worker thread lists the folder
//! every two seconds and reports when the supported files in it changed, which needs no code
//! per operating system.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use doublefish_core::calibration::clip_calibration::{self, RecordedLensLayout};
use doublefish_core::ffmpeg::{exporter, media_probe, preview_renderer};
use doublefish_core::{CancellationToken, CancellationTokenSource, TimeSpan};

use crate::app::AppState;
use crate::clip::{file_name, is_supported_path};
use crate::field_values::format_count;
use crate::jobs::AppEvent;
use crate::preview::{decode_png, Picture};

pub const MEDIA_FILTERS: [(&str, i32); 3] = [("All media", 0), ("Videos", 1), ("Photos", 2)];
pub const LENS_FILTERS: [(&str, i32); 3] = [("All lenses", 0), ("2D", 1), ("3D", 2)];

/// `ThumbnailWidth`.
const THUMBNAIL_WIDTH: i32 = 240;
/// `ThumbnailCacheSize`.
const THUMBNAIL_CACHE_SIZE: usize = 80;
/// How often the watched folder is listed.
const FOLDER_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// The recorded lens arrangement of a clip, for the lens filter (`RecordedLensLayout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensLayout {
    Unknown,
    Single,
    Dual,
}

impl From<RecordedLensLayout> for LensLayout {
    fn from(layout: RecordedLensLayout) -> LensLayout {
        match layout {
            RecordedLensLayout::Unknown => LensLayout::Unknown,
            RecordedLensLayout::Single => LensLayout::Single,
            RecordedLensLayout::Dual => LensLayout::Dual,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FolderClip {
    pub path: String,
    pub name: String,
    pub is_photo: bool,
    pub lens_layout: Option<LensLayout>,
    /// "Waiting for stabilization analysis" and the like, under the name.
    pub stabilization_status: Option<String>,
    /// The size and the time of the last change of the file, when a folder was listed.
    pub file_state: Option<(u64, SystemTime)>,
}

impl FolderClip {
    pub fn new(path: &str) -> FolderClip {
        FolderClip {
            path: path.to_owned(),
            name: file_name(path),
            is_photo: media_probe::is_jpeg_still_path(path),
            lens_layout: None,
            stabilization_status: None,
            file_state: None,
        }
    }

    /// Whether this is the file `other` was read from, with the same content as far as a listing shows.
    fn is_unchanged(&self, other: &FolderClip) -> bool {
        self.path == other.path && self.file_state.is_some() && self.file_state == other.file_state
    }
}

/// What `LoadFolderAsync` does once the folder is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderPurpose {
    pub preferred_clip: Option<String>,
    /// The folder of the last session, reopened at start: no message box when it is empty.
    pub restoring: bool,
}

pub enum LibraryEvent {
    FolderRead { job: u64, folder: String, purpose: FolderPurpose, result: Result<Vec<FolderClip>, String> },
    /// The watched folder holds other supported files than before.
    FolderChanged { watch: u64, clips: Vec<FolderClip> },
    LensLayouts { job: u64, layouts: Vec<(String, LensLayout)> },
    Thumbnail { operation: u64, path: String, picture: Option<Picture> },
    /// "Save clip edits…" and "Load clip edits…" (`portable_ui.rs`).
    Portable(crate::portable_ui::PortableEvent),
}

/// The picture of a clip in the thumbnail view.
#[derive(Clone, Debug)]
pub enum Thumbnail {
    Ready(Arc<Picture>),
    /// The clip has no readable picture; it is not tried again.
    Failed,
}

/// The Media panel's list.
#[derive(Default)]
pub struct Library {
    /// `_workingFolder`: the folder being browsed; `None` for a hand-picked group of files.
    pub working_folder: Option<String>,
    pub clips: Vec<FolderClip>,
    pub media_filter: i32,
    pub lens_filter: i32,
    /// `CompactMediaList`: the list view (no thumbnails).
    pub compact: bool,
    /// Changes with every new list of clips (`SetBrowserItems`).
    pub generation: u64,
    /// The clip shown as selected (`ClipBrowser.SelectedItem`).
    pub selected: Option<String>,
    /// The selection changed from outside the list: bring it into view (`ScrollIntoView`).
    pub scroll_to_selected: bool,
    /// A status line to show once this clip is open and its preview is ready.
    pub status_after_load: Option<(String, String)>,
    // The background work. Crate-visible only so that `Library { .., ..Library::default() }`
    // can be written outside this module; use the functions below.
    pub(crate) job_counter: u64,
    pub(crate) folder_job: Option<(u64, CancellationTokenSource)>,
    pub(crate) lens_layout_job: Option<(u64, CancellationTokenSource)>,
    pub(crate) watcher: Option<(u64, CancellationTokenSource)>,
    pub(crate) thumbnail_operation: Option<(u64, CancellationTokenSource)>,
    /// The clip whose thumbnail is being read (one at a time, like `_thumbnailDecoder`).
    pub(crate) thumbnail_job: Option<String>,
    pub(crate) thumbnails: HashMap<String, Thumbnail>,
    /// The ready thumbnails, least recently shown first (`_thumbnailCache`).
    pub(crate) thumbnail_order: VecDeque<String>,
}

impl Library {
    /// `PassesMediaTypeFilter`.
    fn passes_media_type_filter(&self, clip: &FolderClip) -> bool {
        match self.media_filter {
            1 => !clip.is_photo,
            2 => clip.is_photo,
            _ => true,
        }
    }

    /// `PassesMediaFilter`.
    pub fn passes_media_filter(&self, clip: &FolderClip) -> bool {
        self.passes_media_type_filter(clip)
            && match self.lens_filter {
                1 => clip.lens_layout == Some(LensLayout::Single),
                2 => clip.lens_layout == Some(LensLayout::Dual),
                _ => true,
            }
    }

    /// The clips the two filters let through, as indices into `clips`.
    pub fn visible(&self) -> Vec<usize> {
        self.clips.iter().enumerate().filter(|(_, clip)| self.passes_media_filter(clip)).map(|(index, _)| index).collect()
    }

    /// The line under the list (`ClipBrowserSummary`).
    pub fn summary(&self) -> String {
        let count = self.visible().len();
        let total = self.clips.len();
        let pending = self.lens_filter != 0
            && self.clips.iter().any(|clip| clip.lens_layout.is_none() && self.passes_media_type_filter(clip));
        if pending {
            return "Reading recorded lens types…".to_owned();
        }
        match (count, total) {
            (0, 0) => "No media".to_owned(),
            (1, 1) => "1 item".to_owned(),
            (count, total) if count == total => format!("{} items", format_count(count as i64)),
            (count, total) => format!("{} of {} items", format_count(count as i64), format_count(total as i64)),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_reading_folder(&self) -> bool {
        self.folder_job.is_some()
    }

    pub fn thumbnail(&self, path: &str) -> Option<&Thumbnail> {
        self.thumbnails.get(path)
    }

    /// `TouchThumbnail`: this picture was shown; the least recently shown one goes when there
    /// are too many.
    fn touch_thumbnail(&mut self, path: &str) {
        if self.thumbnail_order.back().is_some_and(|last| last == path) {
            return;
        }
        self.thumbnail_order.retain(|other| other != path);
        self.thumbnail_order.push_back(path.to_owned());
        if self.thumbnail_order.len() > THUMBNAIL_CACHE_SIZE {
            if let Some(oldest) = self.thumbnail_order.pop_front() {
                self.thumbnails.remove(&oldest);
            }
        }
    }

    /// `StopLensLayoutWork`.
    fn stop_lens_layout_work(&mut self) {
        if let Some((_, operation)) = self.lens_layout_job.take() {
            operation.cancel();
        }
    }

    /// `StopThumbnailWork`.
    fn stop_thumbnail_work(&mut self) {
        if let Some((_, operation)) = self.thumbnail_operation.take() {
            operation.cancel();
        }
        self.thumbnail_job = None;
    }

    /// `StopFolderWatching`.
    fn stop_folder_watching(&mut self) {
        if let Some((_, operation)) = self.watcher.take() {
            operation.cancel();
        }
    }

    fn next_job(&mut self) -> u64 {
        self.job_counter += 1;
        self.job_counter
    }
}

/// `PathsMatch`.
fn paths_match(first: &str, second: Option<&str>) -> bool {
    second.is_some_and(|second| first.to_lowercase() == second.to_lowercase())
}

/// `Path.GetFullPath`.
fn full_path(path: &str) -> String {
    std::path::absolute(path).map_or_else(|_| path.to_owned(), |full| full.to_string_lossy().into_owned())
}

/// `Path.TrimEndingDirectorySeparator`: a root keeps its separator.
fn trim_ending_directory_separator(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['\\', '/']);
    let is_root = trimmed.is_empty() || trimmed.ends_with(':');
    if is_root || trimmed.len() == path.len() { path } else { trimmed }
}

/// `_inputPath`: the clip that is open.
fn input_path(state: &AppState) -> Option<String> {
    state.session.as_ref().map(|session| session.clip.media.path.clone())
}

/// `FolderClips.Read`: the supported files directly inside a folder, by name. Not in the C#: the file an
/// export of this window is still writing is left out.
pub fn read_folder(directory: &str, cancellation: &CancellationToken) -> Result<Vec<FolderClip>, String> {
    let describe = |error: std::io::Error| format!("Couldn’t read clips from “{directory}”. {error}");
    let canceled = || "The operation was canceled.".to_owned();
    let mut clips = Vec::new();
    for entry in std::fs::read_dir(full_path(directory)).map_err(describe)? {
        if cancellation.is_cancellation_requested() {
            return Err(canceled());
        }
        let entry = entry.map_err(describe)?;
        let path = entry.path();
        let text = path.to_string_lossy();
        if is_supported_path(&text) && path.is_file() && !exporter::is_unfinished_output(&text) {
            let file_state = path.metadata().ok().and_then(|file| Some((file.len(), file.modified().ok()?)));
            clips.push(FolderClip { file_state, ..FolderClip::new(&text) });
        }
    }
    // `OrderBy(Name, OrdinalIgnoreCase).ThenBy(Name, Ordinal)`.
    clips.sort_by(|first, second| {
        first.name.to_uppercase().cmp(&second.name.to_uppercase()).then_with(|| first.name.cmp(&second.name))
    });
    if cancellation.is_cancellation_requested() { Err(canceled()) } else { Ok(clips) }
}

/// `FolderClips.ReadLensLayoutsAsync`: the recorded lens layout of each path, four files at a
/// time. A clip that disappeared or has no readable metadata counts as unknown. `None` when
/// cancelled.
pub fn read_lens_layouts(paths: &[String], cancellation: &CancellationToken) -> Option<Vec<LensLayout>> {
    let next = AtomicUsize::new(0);
    let layouts = Mutex::new(vec![LensLayout::Unknown; paths.len()]);
    std::thread::scope(|scope| {
        for _ in 0..paths.len().min(4) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= paths.len() || cancellation.is_cancellation_requested() {
                    return;
                }
                if let Ok(layout) = clip_calibration::read_recorded_lens_layout(&paths[index], cancellation) {
                    if let Ok(mut layouts) = layouts.lock() {
                        layouts[index] = layout.into();
                    }
                }
            });
        }
    });
    if cancellation.is_cancellation_requested() {
        return None;
    }
    layouts.into_inner().ok()
}

/// The picture of `LoadVisibleThumbnailAsync`: the `.THM` file a Cinema RAW Light clip has beside
/// it, else the first frame of the source, at most 240 pixels wide.
pub fn read_thumbnail(path: &str, cancellation: &CancellationToken) -> Result<Picture, String> {
    let thumbnail_path = format!("{path}.THM");
    let is_crm = std::path::Path::new(path).extension().is_some_and(|extension| extension.eq_ignore_ascii_case("crm"));
    let source = if is_crm && std::path::Path::new(&thumbnail_path).is_file() { thumbnail_path.as_str() } else { path };
    let png = preview_renderer::render_source_frame_of_path(source, TimeSpan::ZERO, THUMBNAIL_WIDTH, cancellation)
        .map_err(|error| error.to_string())?;
    decode_png(&png)
}

// ---- opening media --------------------------------------------------------------------------

/// `ShowNoSupportedMedia`.
fn show_no_supported_media(state: &mut AppState, message: String) {
    // A message box only in the real window: not in a check run and not in tests.
    if state.persist_preferences && !cfg!(test) {
        let _ = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Info)
            .set_title("No supported media")
            .set_description(message.as_str())
            .set_buttons(rfd::MessageButtons::Ok)
            .show();
    }
    state.set_status(message);
}

/// `LoadMediaSelectionAsync`: files or one folder, from the dialog or dropped on the window.
pub fn load_media_selection(state: &mut AppState, paths: Vec<String>) {
    if state.closing || paths.is_empty() {
        return;
    }
    if paths.len() == 1 {
        let path = &paths[0];
        if std::path::Path::new(path).is_dir() {
            load_folder(state, path, None, false);
        } else if std::path::Path::new(path).is_file() {
            state.load_clip(path);
        } else {
            state.set_status(format!("Couldn’t find “{}”.", file_name(path)));
        }
        return;
    }

    if let Some((_, operation)) = state.library.folder_job.take() {
        operation.cancel();
    }
    let supported: Vec<&String> =
        paths.iter().filter(|path| is_supported_path(path) && std::path::Path::new(path.as_str()).is_file()).collect();
    let mut clips: Vec<FolderClip> = Vec::new();
    for path in &supported {
        let full = full_path(path);
        if !clips.iter().any(|clip| paths_match(&clip.path, Some(&full))) {
            clips.push(FolderClip::new(&full));
        }
    }
    if clips.is_empty() {
        show_no_supported_media(state, "The selection contains no supported videos or JPEG photos.".to_owned());
        return;
    }

    let input = input_path(state);
    let selection =
        clips.iter().find(|clip| paths_match(&clip.path, input.as_deref())).unwrap_or(&clips[0]).path.clone();
    let skipped = paths.len() - supported.len();
    set_browser_items(state, clips, Some(selection.clone()), None);
    let already_open = paths_match(&selection, input.as_deref());
    if !already_open {
        state.load_clip(&selection);
    }
    if skipped > 0 {
        let message = format!(
            "Skipped {} {}. A multi-file selection accepts supported videos and JPEG photos.",
            format_count(skipped as i64),
            if skipped == 1 { "item" } else { "items" }
        );
        if already_open {
            state.set_status(message);
        } else {
            state.library.status_after_load = Some((selection, message));
        }
    }
}

/// `OpenFolder` and `LoadFolderAsync`: lists the folder, then opens `preferred_clip`, or keeps
/// the open clip when it is in the folder, or opens the first clip.
pub fn load_folder(state: &mut AppState, path: &str, preferred_clip: Option<String>, restoring: bool) {
    if state.closing {
        return;
    }
    // An empty or fully filtered folder won't start another clip to supersede the old one.
    state.cancel_pending_clip_open();
    state.library.status_after_load = None;
    let folder = full_path(path);
    state.set_status("Reading folder…");
    if let Some((_, operation)) = state.library.folder_job.take() {
        operation.cancel();
    }
    let job = state.library.next_job();
    let operation = CancellationTokenSource::new();
    let token = operation.token();
    state.library.folder_job = Some((job, operation));
    let read_layouts = state.library.lens_filter != 0;
    let purpose = FolderPurpose { preferred_clip, restoring };
    state.jobs.emitter.spawn("folder", move |emitter| {
        let mut result = read_folder(&folder, &token);
        if let (Ok(clips), true) = (&mut result, read_layouts) {
            let paths: Vec<String> = clips.iter().map(|clip| clip.path.clone()).collect();
            if let Some(layouts) = read_lens_layouts(&paths, &token) {
                for (clip, layout) in clips.iter_mut().zip(layouts) {
                    clip.lens_layout = Some(layout);
                }
            }
        }
        emitter.emit(AppEvent::Library(LibraryEvent::FolderRead { job, folder, purpose, result }));
    });
}

/// `RestoreMediaFolder`: reopens the folder and clip of the last session.
pub fn restore_media_folder(state: &mut AppState) {
    let Some(folder) = state.preferences.working_folder.clone().filter(|folder| std::path::Path::new(folder).is_dir()) else {
        return;
    };
    let clip = state.preferences.active_folder_clip.clone();
    load_folder(state, &folder, clip, true);
}

/// The second half of `LoadFolderAsync`.
fn folder_read(state: &mut AppState, folder: String, purpose: FolderPurpose, result: Result<Vec<FolderClip>, String>) {
    let clips = match result {
        Ok(clips) => clips,
        Err(message) => {
            state.set_status(message);
            return;
        }
    };
    let input = input_path(state);
    let wanted = purpose.preferred_clip.or_else(|| input.clone());
    let library = &state.library;
    let selection = clips
        .iter()
        .find(|clip| library.passes_media_filter(clip) && paths_match(&clip.path, wanted.as_deref()))
        .or_else(|| clips.iter().find(|clip| library.passes_media_filter(clip)))
        .map(|clip| clip.path.clone());
    let count = clips.len();
    set_browser_items(state, clips, selection.clone(), Some(folder.clone()));
    if count == 0 {
        let folder_name = file_name(trim_ending_directory_separator(&folder));
        let shown = if folder_name.is_empty() { folder.as_str() } else { folder_name.as_str() };
        let message = format!("“{shown}” contains no supported videos or JPEG photos.");
        if purpose.restoring {
            state.set_status(message);
        } else {
            show_no_supported_media(state, message);
        }
        return;
    }

    match selection {
        Some(path) if !paths_match(&path, input.as_deref()) => state.load_clip(&path),
        _ => state.set_status(format!("{} items in this folder", format_count(count as i64))),
    }
}

/// `SyncFolderSelection`: selects the clip that is being opened; a clip that is not in the list
/// becomes the list.
pub fn sync_folder_selection(state: &mut AppState, path: &str) {
    let full = full_path(path);
    if let Some(clip) = state.library.clips.iter().find(|clip| paths_match(&clip.path, Some(&full))) {
        let listed = clip.path.clone();
        if state.library.selected.as_deref() != Some(listed.as_str()) {
            state.library.selected = Some(listed);
            state.library.scroll_to_selected = true;
        }
        return;
    }
    set_browser_items(state, vec![FolderClip::new(&full)], Some(full), None);
}

/// `SetBrowserItems`. The C# drops every picture here; the ones of unchanged files are kept.
fn set_browser_items(state: &mut AppState, mut clips: Vec<FolderClip>, selection: Option<String>, folder: Option<String>) {
    let library = &mut state.library;
    library.stop_lens_layout_work();
    let kept: HashSet<&str> = {
        let previous: HashMap<&str, &FolderClip> = library.clips.iter().map(|clip| (clip.path.as_str(), clip)).collect();
        let unchanged = |clip: &&FolderClip| previous.get(clip.path.as_str()).is_some_and(|previous| clip.is_unchanged(previous));
        clips.iter().filter(unchanged).map(|clip| clip.path.as_str()).collect()
    };
    // A picture that could not be read is tried again: the file may have been incomplete.
    library.thumbnails.retain(|path, thumbnail| kept.contains(path.as_str()) && matches!(thumbnail, Thumbnail::Ready(_)));
    library.thumbnail_order.retain(|path| kept.contains(path.as_str()));
    if !library.thumbnail_job.as_ref().is_some_and(|path| kept.contains(path.as_str())) {
        library.stop_thumbnail_work();
        library.thumbnail_operation = Some((library.next_job(), CancellationTokenSource::new()));
    }

    // `RestoreFolderStabilizationStatus`: the lines under the names stay with their clips.
    for clip in &mut clips {
        if let Some(previous) = library.clips.iter().find(|previous| previous.path == clip.path) {
            clip.stabilization_status.clone_from(&previous.stabilization_status);
        }
    }
    library.clips = clips;
    library.generation += 1;
    library.selected = selection;
    library.scroll_to_selected = true;
    set_working_folder(state, folder);
    update_lens_filter(state);
}

/// `SetWorkingFolder`: remembers the folder and watches it.
fn set_working_folder(state: &mut AppState, folder: Option<String>) {
    let folder = folder.map(|folder| trim_ending_directory_separator(&folder).to_owned());
    let unchanged = match (&folder, &state.library.working_folder) {
        (Some(new), Some(old)) => new.to_lowercase() == old.to_lowercase(),
        (None, None) => true,
        _ => false,
    };
    if unchanged && (folder.is_none() || state.library.watcher.is_some()) {
        return;
    }
    if !unchanged {
        crate::corrections::working_folder_changed(state);
    }
    state.library.stop_folder_watching();
    state.library.working_folder.clone_from(&folder);
    let Some(folder) = folder else { return };

    let watch = state.library.next_job();
    let operation = CancellationTokenSource::new();
    let token = operation.token();
    state.library.watcher = Some((watch, operation));
    let mut known = state.library.clips.clone();
    let mut listed = Vec::new();
    state.jobs.emitter.spawn("folder-watch", move |emitter| loop {
        let mut waited = Duration::ZERO;
        while waited < FOLDER_POLL_INTERVAL {
            if token.is_cancellation_requested() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
            waited += Duration::from_millis(100);
        }
        // A folder that cannot be read right now (a drive that sleeps) is tried again.
        let Ok(clips) = read_folder(&folder, &token) else { continue };
        // Not in the C#: a file with other content is reported too, once it stopped changing.
        let changed = !same_files(&clips, &known) || (clips != known && clips == listed);
        listed.clone_from(&clips);
        if changed && !token.is_cancellation_requested() {
            known.clone_from(&clips);
            emitter.emit(AppEvent::Library(LibraryEvent::FolderChanged { watch, clips }));
        }
    });
}

/// Whether two lists name the same files.
fn same_files(first: &[FolderClip], second: &[FolderClip]) -> bool {
    first.iter().map(|clip| &clip.path).eq(second.iter().map(|clip| &clip.path))
}

/// `RefreshWatchedFolder`: files were added to, renamed in or removed from the folder, or changed.
fn folder_changed(state: &mut AppState, mut clips: Vec<FolderClip>) {
    let library = &state.library;
    if state.closing || library.folder_job.is_some() {
        return;
    }
    let Some(folder) = library.working_folder.clone() else { return };
    if same_files(&clips, &library.clips) && clips.iter().zip(&library.clips).all(|(clip, listed)| clip.is_unchanged(listed)) {
        return;
    }
    // A file that stayed as it was keeps what was read about it.
    for clip in &mut clips {
        if let Some(previous) = library.clips.iter().find(|previous| clip.is_unchanged(previous)) {
            clip.lens_layout = previous.lens_layout;
        }
    }
    let input = input_path(state);
    let selection = clips.iter().find(|clip| paths_match(&clip.path, input.as_deref())).map(|clip| clip.path.clone());
    // The list stays where the user scrolled it unless another clip is selected now.
    let scroll_to_selected = library.scroll_to_selected || library.selected != selection;
    set_browser_items(state, clips, selection, Some(folder));
    state.library.scroll_to_selected = scroll_to_selected;
}

/// `UpdateLensFilterAsync`: reads the recorded lens layouts when the lens filter needs them.
/// Called when the list or the filter changed (the window calls it every frame; it is cheap).
pub fn update_lens_filter(state: &mut AppState) {
    let library = &mut state.library;
    if library.lens_filter == 0 {
        library.stop_lens_layout_work();
        return;
    }
    if state.closing || library.lens_layout_job.is_some() || library.clips.iter().all(|clip| clip.lens_layout.is_some()) {
        return;
    }
    let job = library.next_job();
    let operation = CancellationTokenSource::new();
    let token = operation.token();
    library.lens_layout_job = Some((job, operation));
    let pending: Vec<String> =
        library.clips.iter().filter(|clip| clip.lens_layout.is_none()).map(|clip| clip.path.clone()).collect();
    state.jobs.emitter.spawn("lens-layouts", move |emitter| {
        if let Some(layouts) = read_lens_layouts(&pending, &token) {
            let layouts = pending.into_iter().zip(layouts).collect();
            emitter.emit(AppEvent::Library(LibraryEvent::LensLayouts { job, layouts }));
        }
    });
}

/// `LoadVisibleThumbnailAsync`: `visible` are the clips on screen in the thumbnail view, top
/// first. Reads the first one that has no picture yet, one at a time.
pub fn request_thumbnails(state: &mut AppState, visible: &[String]) {
    let library = &mut state.library;
    if state.closing || library.compact {
        return;
    }
    let Some((operation, token)) = library.thumbnail_operation.as_ref().map(|(job, source)| (*job, source.token())) else { return };
    for path in visible {
        if matches!(library.thumbnails.get(path), Some(Thumbnail::Ready(_))) {
            library.touch_thumbnail(path);
        }
    }
    if library.thumbnail_job.is_some() {
        return;
    }
    let Some(path) = visible.iter().find(|path| !library.thumbnails.contains_key(*path)).cloned() else { return };
    library.thumbnail_job = Some(path.clone());
    state.jobs.emitter.spawn("thumbnail", move |emitter| {
        let picture = read_thumbnail(&path, &token).ok();
        emitter.emit(AppEvent::Library(LibraryEvent::Thumbnail { operation, path, picture }));
    });
}

/// The list's keyboard: selects (and opens) the clip `step` rows from the selected one; `edge`
/// jumps to the first (false) or last (true) clip.
pub fn select_relative(state: &mut AppState, step: i64, edge: Option<bool>) {
    let visible = state.library.visible();
    if visible.is_empty() {
        return;
    }
    let selected = state.library.selected.clone();
    let current = visible.iter().position(|index| paths_match(&state.library.clips[*index].path, selected.as_deref()));
    let last = visible.len() as i64 - 1;
    let target = match (edge, current) {
        (Some(false), _) => 0,
        (Some(true), _) => last,
        (None, Some(current)) => (current as i64 + step).clamp(0, last),
        (None, None) => if step < 0 { last } else { 0 },
    };
    let path = state.library.clips[visible[target as usize]].path.clone();
    select_clip(state, &path);
}

/// `FolderClipChanged`: the user picked a clip in the list.
pub fn select_clip(state: &mut AppState, path: &str) {
    state.library.selected = Some(path.to_owned());
    state.library.scroll_to_selected = true;
    if !paths_match(path, input_path(state).as_deref()) || state.is_opening() {
        state.load_clip(path);
    }
}

/// Whether the clip that was asked for is open with its preview on screen: `None` while it is
/// still being opened or rendered.
pub fn preview_settled(state: &AppState, path: &str) -> Option<bool> {
    if state.is_opening() {
        return None;
    }
    if !paths_match(path, input_path(state).as_deref()) {
        return Some(false);
    }
    if state.picture.is_some() {
        return Some(true);
    }
    // No picture yet: it is being rendered (or an analysis runs first), unless the clip has none.
    let no_preview = !state.clip_usable() || state.preview_hint.as_deref() == Some("No preview available");
    if no_preview { Some(false) } else { None }
}

/// Shows the status line that waited for a clip to open (the C# sets it after `LoadClipAsync`).
pub fn poll_status_after_load(state: &mut AppState) {
    let Some((path, _)) = &state.library.status_after_load else { return };
    let Some(settled) = preview_settled(state, path) else { return };
    if let (Some((_, message)), true) = (state.library.status_after_load.take(), settled) {
        state.set_status(message);
    }
}

/// `StopLibraryWork`: the window closes.
pub fn stop_library_work(state: &mut AppState) {
    let library = &mut state.library;
    if let Some((_, operation)) = library.folder_job.take() {
        operation.cancel();
    }
    library.stop_lens_layout_work();
    library.stop_folder_watching();
    library.stop_thumbnail_work();
}

/// What the library's workers reported.
pub fn handle_event(state: &mut AppState, event: LibraryEvent) {
    match event {
        LibraryEvent::FolderRead { job, folder, purpose, result } => {
            if state.library.folder_job.as_ref().is_some_and(|(current, _)| *current == job) {
                state.library.folder_job = None;
                folder_read(state, folder, purpose, result);
            }
        }
        LibraryEvent::FolderChanged { watch, clips } => {
            if state.library.watcher.as_ref().is_some_and(|(current, _)| *current == watch) {
                folder_changed(state, clips);
            }
        }
        LibraryEvent::LensLayouts { job, layouts } => {
            let library = &mut state.library;
            if library.lens_layout_job.as_ref().is_some_and(|(current, _)| *current == job) {
                library.lens_layout_job = None;
                for (path, layout) in layouts {
                    if let Some(clip) = library.clips.iter_mut().find(|clip| clip.path == path) {
                        clip.lens_layout = Some(layout);
                    }
                }
            }
        }
        LibraryEvent::Thumbnail { operation, path, picture } => {
            let library = &mut state.library;
            if library.thumbnail_operation.as_ref().is_none_or(|(current, _)| *current != operation) {
                return;
            }
            library.thumbnail_job = None;
            match picture {
                Some(picture) => {
                    library.thumbnails.insert(path.clone(), Thumbnail::Ready(Arc::new(picture)));
                    library.touch_thumbnail(&path);
                }
                None => {
                    library.thumbnails.insert(path, Thumbnail::Failed);
                }
            }
        }
        LibraryEvent::Portable(event) => crate::portable_ui::handle_event(state, event),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preferences::AppPreferences;
    use std::time::Instant;

    fn folder_with(name: &str, files: &[&str]) -> std::path::PathBuf {
        let folder = crate::clip_edits::tests::test_folder(name);
        std::fs::create_dir_all(folder.join("sub")).unwrap();
        for file in files {
            std::fs::write(folder.join(file), b"x").unwrap();
        }
        folder
    }

    fn wait_for(state: &mut AppState, what: &str, done: impl Fn(&AppState) -> bool) {
        let started = Instant::now();
        while !done(state) {
            state.handle_events();
            assert!(started.elapsed() < Duration::from_secs(30), "timed out waiting for {what}; status: {}", state.status);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn names(state: &AppState) -> Vec<&str> {
        state.library.clips.iter().map(|clip| clip.name.as_str()).collect()
    }

    #[test]
    fn reads_supported_files_in_name_order() {
        let folder = folder_with("library-read", &["b.MP4", "a.jpg", "notes.txt", "C.crm", "sub/inner.mp4"]);
        let clips = read_folder(&folder.to_string_lossy(), &CancellationToken::none()).unwrap();
        let names: Vec<&str> = clips.iter().map(|clip| clip.name.as_str()).collect();
        assert_eq!(names, ["a.jpg", "b.MP4", "C.crm"]);
        assert!(clips[0].is_photo && !clips[1].is_photo);

        let mut library = Library { clips, ..Library::default() };
        assert_eq!(library.summary(), "3 items");
        library.media_filter = 1;
        assert_eq!(library.visible(), [1, 2]);
        assert_eq!(library.summary(), "2 of 3 items");
        library.media_filter = 2;
        assert_eq!(library.visible(), [0]);
        assert_eq!(library.summary(), "1 of 3 items");
        library.media_filter = 0;
        library.lens_filter = 2;
        assert_eq!(library.visible(), Vec::<usize>::new(), "layouts are not read yet");
        assert_eq!(library.summary(), "Reading recorded lens types…");
        for clip in &mut library.clips {
            clip.lens_layout = Some(LensLayout::Unknown);
        }
        assert_eq!(library.summary(), "0 of 3 items");
        library.clips[1].lens_layout = Some(LensLayout::Dual);
        assert_eq!(library.visible(), [1]);
        library.lens_filter = 1;
        library.clips[2].lens_layout = Some(LensLayout::Single);
        assert_eq!(library.visible(), [2]);
        let _ = std::fs::remove_dir_all(&folder);

        assert!(read_folder(&folder.to_string_lossy(), &CancellationToken::none()).unwrap_err().starts_with("Couldn’t read clips from"));
        assert_eq!(Library::default().summary(), "No media");
        let one = Library { clips: vec![FolderClip::new("a.mp4")], ..Library::default() };
        assert_eq!(one.summary(), "1 item");
        let cancelled = CancellationTokenSource::new();
        cancelled.cancel();
        assert_eq!(read_lens_layouts(&["a.mp4".to_owned()], &cancelled.token()), None);
    }

    #[test]
    fn lens_layouts_of_unreadable_files_are_unknown() {
        let folder = folder_with("library-layouts", &["a.mp4", "b.jpg"]);
        let paths = vec![
            folder.join("a.mp4").to_string_lossy().into_owned(),
            folder.join("b.jpg").to_string_lossy().into_owned(),
            folder.join("gone.mp4").to_string_lossy().into_owned(),
        ];
        assert_eq!(read_lens_layouts(&paths, &CancellationToken::none()), Some(vec![LensLayout::Unknown; 3]));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn thumbnail_cache_drops_the_least_recently_shown() {
        let mut library = Library::default();
        let picture = Arc::new(Picture { width: 1, height: 1, rgb: vec![0, 0, 0] });
        for index in 0..THUMBNAIL_CACHE_SIZE + 1 {
            let path = format!("{index}.mp4");
            library.thumbnails.insert(path.clone(), Thumbnail::Ready(picture.clone()));
            library.touch_thumbnail(&path);
            if index == 1 {
                // The first picture is shown again: the second is now the oldest.
                library.touch_thumbnail("0.mp4");
            }
        }
        assert_eq!(library.thumbnails.len(), THUMBNAIL_CACHE_SIZE);
        assert!(library.thumbnail("0.mp4").is_some() && library.thumbnail("1.mp4").is_none());
    }

    #[test]
    fn a_refresh_keeps_the_pictures_of_unchanged_files() {
        let folder = folder_with("library-pictures", &["a.mp4", "b.mp4", "c.mp4", "d.mp4"]);
        let mut state = AppState::new(None, AppPreferences::default());
        load_media_selection(&mut state, vec![folder.to_string_lossy().into_owned()]);
        wait_for(&mut state, "the folder", |state| !state.library.is_reading_folder());
        let path = |name: &str| folder.join(name).to_string_lossy().into_owned();
        let picture = Arc::new(Picture { width: 1, height: 1, rgb: vec![0, 0, 0] });
        for name in ["a.mp4", "b.mp4", "c.mp4"] {
            state.library.thumbnails.insert(path(name), Thumbnail::Ready(picture.clone()));
            state.library.touch_thumbnail(&path(name));
        }
        state.library.thumbnails.insert(path("d.mp4"), Thumbnail::Failed);
        // The picture of `a.mp4` is being read again when the folder changes.
        state.library.thumbnail_job = Some(path("a.mp4"));
        let operation = state.library.thumbnail_operation.as_ref().unwrap().0;
        state.library.scroll_to_selected = false;

        // One file goes, one appears, one gets other content and one could not be read before.
        std::fs::remove_file(folder.join("b.mp4")).unwrap();
        std::fs::write(folder.join("c.mp4"), b"longer").unwrap();
        std::fs::write(folder.join("e.mp4"), b"x").unwrap();
        let clips = read_folder(&folder.to_string_lossy(), &CancellationToken::none()).unwrap();
        folder_changed(&mut state, clips);
        assert_eq!(names(&state), ["a.mp4", "c.mp4", "d.mp4", "e.mp4"]);
        assert!(matches!(state.library.thumbnail(&path("a.mp4")), Some(Thumbnail::Ready(_))));
        assert_eq!((state.library.thumbnails.len(), state.library.thumbnail_order.len()), (1, 1));
        assert_eq!(state.library.thumbnail_job, Some(path("a.mp4")), "the read of an unchanged file goes on");
        assert_eq!(state.library.thumbnail_operation.as_ref().unwrap().0, operation);

        // Other content under the same name is a change too, and it ends the read of that file.
        std::fs::write(folder.join("a.mp4"), b"longer").unwrap();
        let clips = read_folder(&folder.to_string_lossy(), &CancellationToken::none()).unwrap();
        folder_changed(&mut state, clips);
        assert!(state.library.thumbnails.is_empty() && state.library.thumbnail_order.is_empty());
        assert_eq!(state.library.thumbnail_job, None);
        assert_ne!(state.library.thumbnail_operation.as_ref().unwrap().0, operation);
        // A picture of the ended read comes too late.
        handle_event(&mut state, LibraryEvent::Thumbnail { operation, path: path("a.mp4"), picture: None });
        assert!(state.library.thumbnails.is_empty());

        // The same list again changes nothing.
        let generation = state.library.generation;
        let clips = read_folder(&folder.to_string_lossy(), &CancellationToken::none()).unwrap();
        folder_changed(&mut state, clips);
        assert_eq!(state.library.generation, generation);
        stop_library_work(&mut state);
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn directory_separator_is_trimmed_except_on_a_root() {
        assert_eq!(trim_ending_directory_separator("D:\\Clips\\"), "D:\\Clips");
        assert_eq!(trim_ending_directory_separator("D:\\Clips"), "D:\\Clips");
        assert_eq!(trim_ending_directory_separator("D:\\"), "D:\\");
        assert_eq!(trim_ending_directory_separator("/"), "/");
        assert_eq!(trim_ending_directory_separator("/media/clips/"), "/media/clips");
    }

    #[test]
    fn switching_folders_ignores_a_late_clip_error() {
        let empty = folder_with("library-switch", &[]);
        let mut state = AppState::new(None, AppPreferences::default());
        let generation = state.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        state.opening = Some((generation, operation));
        state.library.status_after_load = Some(("z.mp4".into(), "Skipped 2 items.".into()));

        load_folder(&mut state, &empty.to_string_lossy(), None, false);
        wait_for(&mut state, "the empty folder", |state| !state.library.is_reading_folder());
        let status = state.status.clone();
        assert!(status.contains("contains no supported videos or JPEG photos"));

        // A worker can already have sent its result when the folder supersedes the clip.
        state.jobs.emitter.emit(AppEvent::ClipOpened {
            generation,
            path: "z.mp4".into(),
            result: Err(crate::preview::AppError::message("Late clip error")),
        });
        state.handle_events();
        assert_eq!(state.status, status);
        assert!(token.is_cancellation_requested());
        assert!(!state.is_opening());
        assert!(state.library.status_after_load.is_none());
        stop_library_work(&mut state);
        let _ = std::fs::remove_dir_all(empty);
    }

    #[test]
    fn folder_is_listed_filtered_and_refreshed() {
        // Text files with media names: the list needs no readable media, and opening one fails
        // with a message, which is all this test needs of the clip.
        let folder = folder_with("library-folder", &["b.mp4", "a.jpg", "notes.txt"]);
        let folder_text = folder.to_string_lossy().into_owned();
        let mut state = AppState::new(None, AppPreferences { media_filter: 1, ..AppPreferences::default() });

        load_media_selection(&mut state, vec![folder_text.clone()]);
        assert_eq!(state.status, "Reading folder…");
        wait_for(&mut state, "the folder", |state| !state.library.is_reading_folder());
        assert_eq!(names(&state), ["a.jpg", "b.mp4"]);
        assert_eq!(state.library.working_folder.as_deref(), Some(folder_text.as_str()));
        assert_eq!(state.library.summary(), "1 of 2 items");
        // The first clip the filter lets through is selected and opened.
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("b.mp4")));
        wait_for(&mut state, "the clip", |state| !state.is_opening());
        assert!(state.session.is_none(), "a text file is no clip");
        assert_eq!(names(&state), ["a.jpg", "b.mp4"], "a clip of the folder leaves the list as it is");

        // A file appears, another goes: the list follows without being asked.
        std::fs::write(folder.join("c.MOV"), b"x").unwrap();
        std::fs::remove_file(folder.join("a.jpg")).unwrap();
        wait_for(&mut state, "the refresh", |state| state.library.clips.len() == 2 && state.library.clips[1].name == "c.MOV");
        assert_eq!(names(&state), ["b.mp4", "c.MOV"]);
        assert_eq!(state.library.summary(), "2 items");

        // Keyboard: with nothing selected (no clip is open) down selects the first clip, then
        // the next; up at the top stays; End goes to the last.
        assert_eq!(state.library.selected, None);
        select_relative(&mut state, 1, None);
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("b.mp4")));
        select_relative(&mut state, 1, None);
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("c.MOV")));
        select_relative(&mut state, -5, None);
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("b.mp4")));
        select_relative(&mut state, 0, Some(true));
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("c.MOV")));

        // A file from elsewhere becomes the list, and the folder is no longer browsed.
        let other = folder_with("library-elsewhere", &["z.mp4", "y.jpg", "readme.txt"]);
        let file = |name: &str| other.join(name).to_string_lossy().into_owned();
        load_media_selection(&mut state, vec![file("z.mp4")]);
        assert_eq!(names(&state), ["z.mp4"]);
        assert_eq!(state.library.working_folder, None);

        // Several files: the supported ones, in the order given, without doubles.
        load_media_selection(&mut state, vec![file("z.mp4"), file("readme.txt"), file("y.jpg"), file("Z.MP4"), file("gone.mp4")]);
        assert_eq!(names(&state), ["z.mp4", "y.jpg"]);
        assert_eq!(
            state.library.status_after_load.as_ref().map(|(_, message)| message.as_str()),
            Some("Skipped 2 items. A multi-file selection accepts supported videos and JPEG photos.")
        );
        load_media_selection(&mut state, vec![file("readme.txt"), file("gone.mp4")]);
        assert_eq!(state.status, "The selection contains no supported videos or JPEG photos.");
        load_media_selection(&mut state, vec![file("gone.mp4")]);
        assert_eq!(state.status, "Couldn’t find “gone.mp4”.");

        // An empty folder says so.
        let empty = folder_with("library-empty", &["notes.txt"]);
        load_media_selection(&mut state, vec![empty.to_string_lossy().into_owned()]);
        wait_for(&mut state, "the empty folder", |state| !state.library.is_reading_folder());
        assert_eq!(state.status, "“doublefish-app-library-empty-".to_owned() + &format!("{}” contains no supported videos or JPEG photos.", std::process::id()));
        assert!(state.library.clips.is_empty());

        stop_library_work(&mut state);
        for folder in [folder, other, empty] {
            let _ = std::fs::remove_dir_all(folder);
        }
    }

    #[test]
    fn last_folder_and_clip_come_back_at_start() {
        let folder = folder_with("library-restore", &["a.mp4", "b.mp4", "c.jpg"]);
        let preferences = AppPreferences {
            working_folder: Some(folder.to_string_lossy().into_owned()),
            active_folder_clip: Some(folder.join("B.MP4").to_string_lossy().into_owned()),
            compact_media_list: true,
            ..AppPreferences::default()
        };
        let mut state = AppState::new(None, preferences);
        assert!(state.library.compact);
        state.restore_last_folder();
        wait_for(&mut state, "the folder", |state| !state.library.is_reading_folder());
        assert_eq!(names(&state), ["a.mp4", "b.mp4", "c.jpg"]);
        assert!(state.library.selected.as_deref().is_some_and(|path| path.ends_with("b.mp4")));

        // What is saved for the next start.
        state.save_preferences();
        assert_eq!(state.preferences.working_folder, state.library.working_folder);
        assert!(state.preferences.compact_media_list);
        stop_library_work(&mut state);
        let _ = std::fs::remove_dir_all(folder);
    }
}
