//! The stdio worker sends each tool call to the window's normal event queue. AppState stays on
//! the UI thread, while PNG encoding and writes to the client stay off that thread.

use std::io;
use std::path::Path;
use std::sync::mpsc::{channel, Sender};
use std::thread;
use std::time::{Duration, Instant};

use doublefish_cli::mcp::{serve_stdio, DesktopTools};
use serde_json::{json, Map, Value};

use crate::app::AppState;
use crate::jobs::{AppEvent, Emitter};
use crate::preview::{self, DisplayPicture, Picture};
use crate::session::AngleField;

mod colour;
mod corrections;
mod editor;
mod export;

/// Keep the native event loop on the main thread (required on macOS). Clients often connect
/// just to list tools. They can do so and disconnect without starting a GPU or a window.
pub fn wait_for_window() -> io::Result<Option<Sender<Emitter>>> {
    let (open, first_call) = channel();
    let server = thread::Builder::new().name("doublefish-mcp".into()).spawn(move || {
        let mut desktop = Desktop { open, emitter: None };
        let result = serve_stdio(Some(&mut desktop));
        if let Some(emitter) = desktop.emitter {
            if let Err(error) = &result {
                eprintln!("DoubleFish MCP: {error}");
            }
            emitter.request_window_close();
        }
        result
    })?;
    match first_call.recv() {
        Ok(ready) => Ok(Some(ready)),
        Err(_) => {
            server
                .join()
                .map_err(|_| io::Error::other("The MCP worker stopped unexpectedly."))??;
            Ok(None)
        }
    }
}

struct Desktop {
    open: Sender<Sender<Emitter>>,
    emitter: Option<Emitter>,
}

pub struct Request {
    action: Action,
    reply: Sender<Result<Response, String>>,
}

enum Action {
    State,
    WaitFor { key: &'static str, timeout: Duration },
    Open(String),
    OpenFolder(String),
    ListClips { offset: usize, limit: usize },
    Seek(f64),
    Horizon([Option<f64>; 3]),
    Editor(editor::Command),
    Colour(colour::Command),
    Corrections(corrections::Command),
    ExportSettings(export::Command),
    Preview,
    Export(Option<String>),
}

enum Response {
    State(Value),
    Picture(DisplayPicture),
}

fn tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "name": name, "description": description,
        "annotations": {
            "readOnlyHint":matches!(name, "desktop_state" | "desktop_preview" | "desktop_list_clips"),
            "destructiveHint":matches!(name, "desktop_queue_export" | "desktop_cancel_export"), "openWorldHint":false
        },
        "inputSchema": {"type":"object", "properties":properties, "required":required, "additionalProperties":false}
    })
}

impl DesktopTools for Desktop {
    fn tools(&self) -> Vec<Value> {
        let angle = json!({"type":"number", "minimum":AngleField::MINIMUM, "maximum":AngleField::MAXIMUM});
        let mut tools = vec![
            tool("desktop_state", "Read the editor, clip, available settings, analysis and export jobs. Optionally wait for editor_ready or preview_ready. Returns the latest state at timeout or if a person must answer a confirmation. The first call opens this window.", json!({"wait_for":{"type":"string","enum":["editor_ready","preview_ready"]},"timeout_ms":{"type":"integer","minimum":0,"maximum":30000,"default":5000,"description":"Maximum wait in milliseconds when wait_for is present."}}), &[]),
            tool("desktop_open_clip", "Open a local video or JPEG in the editor. Opening is asynchronous. Poll desktop_state until editor_ready is true or the status reports an error.", json!({"path":{"type":"string","description":"Absolute path to the media file."}}), &["path"]),
            tool("desktop_open_folder", "Browse a local media folder. The editor loads its first or current clip. Wait for reading_folder to clear before listing its contents.", json!({"path":{"type":"string","description":"Absolute folder path."}}), &["path"]),
            tool("desktop_list_clips", "List supported media from the current library in browser order. Pass a returned path to desktop_open_clip. Use next_offset to retrieve another page.", json!({"offset":{"type":"integer","minimum":0,"default":0},"limit":{"type":"integer","minimum":1,"maximum":100,"default":25}}), &[]),
            tool("desktop_seek", "Pause and move the editor playhead to a time in seconds. Use clip.last_frame_seconds for the final frame.", json!({"seconds":{"type":"number","minimum":0}}), &["seconds"]),
            tool("desktop_set_horizon", "Set one or more manual horizon angles in degrees. Omitted axes keep their current values. The editor saves these clip edits normally.", json!({"pan":angle,"tilt":angle,"roll":angle}), &[]),
            tool("desktop_preview", "Return the current editor preview frame as a PNG, up to 1024 pixels on its longest edge. Wait for desktop_state.preview_ready after editing or seeking.", json!({}), &[]),
            tool("desktop_queue_export", "Queue the active clip using its live edits and export settings. Omit output_path to use clip.output_path from desktop_state. A person answers any confirmation in the window. Poll desktop_state for job progress.", json!({"output_path":{"type":"string","description":"Optional absolute destination, including the extension for the selected format. For a DPX sequence use its destination folder."}}), &[]),
        ];
        tools.extend(editor::tools());
        tools.extend(corrections::tools());
        tools.extend(colour::tools());
        tools.extend(export::tools());
        tools
    }

    fn call(&mut self, name: &str, arguments: &Map<String, Value>) -> Result<Value, String> {
        let action = Action::parse(name, arguments)?;
        let closed = |_| "The DoubleFish window is unavailable.".to_owned();
        if self.emitter.is_none() {
            let (ready, window) = channel();
            self.open
                .send(ready)
                .map_err(|_| "The DoubleFish window could not start.".to_owned())?;
            self.emitter = Some(window.recv().map_err(closed)?);
        }
        let execute = |action| {
            let (reply, result) = channel();
            self.emitter.as_ref().unwrap().emit(AppEvent::Desktop(Request { action, reply }));
            result.recv().map_err(closed)?
        };
        let response = if let Action::WaitFor { key, timeout } = action {
            let deadline = Instant::now() + timeout;
            loop {
                let Response::State(state) = execute(Action::State)? else {
                    unreachable!()
                };
                let remaining = deadline.saturating_duration_since(Instant::now());
                if state[key] == true || !state["confirmation"].is_null() || remaining.is_zero() {
                    break Response::State(state);
                }
                thread::sleep(remaining.min(Duration::from_millis(150)));
            }
        } else {
            execute(action)?
        };
        match response {
            Response::State(state) => Ok(json!({
                "content":[{"type":"text","text":state.to_string()}], "structuredContent":state
            })),
            Response::Picture(image) => {
                let bytes = preview_png(&image)?;
                Ok(json!({"content":[{"type":"image","mimeType":"image/png",
                    "data":doublefish_core::support::base64_encode(&bytes)}]}))
            }
        }
    }
}

impl Action {
    fn parse(name: &str, args: &Map<String, Value>) -> Result<Self, String> {
        let number = |name: &str| {
            args.get(name)
                .and_then(Value::as_f64)
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("{name} must be a finite number."))
        };
        match name {
            "desktop_state" => match args.get("wait_for") {
                None if args.contains_key("timeout_ms") => Err("Supply wait_for when setting timeout_ms.".into()),
                None => Ok(Self::State),
                Some(value) => {
                    let key = match value.as_str() {
                        Some("editor_ready") => "editor_ready",
                        Some("preview_ready") => "preview_ready",
                        _ => return Err("wait_for must be editor_ready or preview_ready.".into()),
                    };
                    let ms = match args.get("timeout_ms") {
                        None => 5000,
                        Some(v) => v
                            .as_u64()
                            .filter(|v| *v <= 30000)
                            .ok_or("timeout_ms must be an integer from 0 to 30000.")?,
                    };
                    Ok(Self::WaitFor {
                        key,
                        timeout: Duration::from_millis(ms),
                    })
                }
            },
            "desktop_open_folder" => {
                let path = args.get("path").and_then(Value::as_str).ok_or("Supply an absolute folder path.")?;
                if !Path::new(path).is_absolute() || !Path::new(path).is_dir() {
                    return Err("Supply an absolute path to an existing folder.".into());
                }
                Ok(Self::OpenFolder(path.to_owned()))
            }
            "desktop_list_clips" => {
                let integer = |key: &str, default| match args.get(key) {
                    None => Ok(default),
                    Some(value) => value
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| format!("{key} must be a nonnegative integer.")),
                };
                let offset = integer("offset", 0)?;
                let limit = integer("limit", 25)?;
                if !(1..=100).contains(&limit) {
                    return Err("limit must be between 1 and 100.".into());
                }
                Ok(Self::ListClips { offset, limit })
            }
            "desktop_open_clip" => {
                let path = args
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("path must be an absolute file path.")?;
                if !Path::new(path).is_absolute() || !crate::clip::is_supported_path(path) || !Path::new(path).is_file() {
                    return Err("Supply an absolute path to an existing supported video or JPEG.".into());
                }
                Ok(Self::Open(path.to_owned()))
            }
            "desktop_seek" => {
                let seconds = number("seconds")?;
                if seconds < 0.0 {
                    return Err("seconds must be zero or greater.".into());
                }
                Ok(Self::Seek(seconds))
            }
            "desktop_set_horizon" => {
                let mut values = [None; 3];
                for (value, axis) in values.iter_mut().zip(["pan", "tilt", "roll"]) {
                    if args.contains_key(axis) {
                        let degrees = number(axis)?;
                        if !(AngleField::MINIMUM..=AngleField::MAXIMUM).contains(&degrees) {
                            return Err(format!(
                                "{axis} must be between {} and {} degrees.",
                                AngleField::MINIMUM,
                                AngleField::MAXIMUM
                            ));
                        }
                        *value = Some(degrees);
                    }
                }
                if values == [None; 3] {
                    return Err("Supply at least one of pan, tilt or roll.".into());
                }
                Ok(Self::Horizon(values))
            }
            "desktop_preview" => Ok(Self::Preview),
            "desktop_playback"
            | "desktop_set_trim"
            | "desktop_set_preview_view"
            | "desktop_select_calibration"
            | "desktop_detect_circles" => editor::Command::parse(name, args).map(Self::Editor),
            "desktop_set_colour" | "desktop_set_raw_development" => colour::Command::parse(name, args).map(Self::Colour),
            "desktop_set_automatic_horizon"
            | "desktop_analyze_alignment"
            | "desktop_set_alignment"
            | "desktop_set_stabilization"
            | "desktop_cancel_stabilization" => corrections::Command::parse(name, args).map(Self::Corrections),
            "desktop_set_export_settings" | "desktop_cancel_export" => export::Command::parse(name, args).map(Self::ExportSettings),
            "desktop_queue_export" => {
                let path = args
                    .get("output_path")
                    .map(|value| {
                        value
                            .as_str()
                            .filter(|path| Path::new(path).is_absolute())
                            .ok_or("output_path must be an absolute path.")
                            .map(str::to_owned)
                    })
                    .transpose()?;
                Ok(Self::Export(path))
            }
            _ => Err(format!("Unknown desktop tool: {name}")),
        }
    }

    fn apply(self, state: &mut AppState) -> Result<Response, String> {
        if state.editor_enabled() {
            crate::raw_development::sync(state);
        }
        match self {
            Self::State => return Ok(Response::State(snapshot(state))),
            Self::ListClips { offset, limit } => {
                if state.library.is_reading_folder() {
                    return Err("The editor is reading the media folder. Retry when reading_folder is false.".into());
                }
                let library = &state.library;
                let clips: Vec<_> = library
                    .clips
                    .iter()
                    .skip(offset)
                    .take(limit)
                    .map(|clip| json!({"path":clip.path, "name":clip.name, "still_image":clip.is_photo}))
                    .collect();
                let end = offset.saturating_add(clips.len());
                return Ok(Response::State(
                    json!({"folder":library.working_folder, "total":library.clips.len(), "offset":offset,
                    "next_offset":(end < library.clips.len()).then_some(end), "clips":clips}),
                ));
            }
            Self::Preview => {
                if !state.library.is_reading_folder() && state.preview_ready() {
                    if let Some(picture) = &state.picture {
                        return Ok(Response::Picture(picture.clone()));
                    }
                }
                return Err(format!("The preview is unavailable. {}", state.status));
            }
            _ => {}
        }
        if let Some(message) = confirmation(state) {
            return Err(format!("DoubleFish is waiting for a response in the window. {message}"));
        }
        if state.closing || state.ffmpeg_setup.visible() || state.batch.is_preparing() || state.batch.picker.is_some() || state.library.is_reading_folder() {
            return Err("The editor is busy. Check desktop_state before retrying.".into());
        }
        if let Self::Open(path) = self {
            if state.library.clips.iter().any(|clip| clip.path == path) {
                crate::library::select_clip(state, &path);
            } else {
                state.open_paths(vec![path]);
            }
            return Ok(Response::State(snapshot(state)));
        }
        if let Self::OpenFolder(path) = self {
            state.open_folder(path, None);
            return Ok(Response::State(snapshot(state)));
        }
        if let Self::ExportSettings(command @ export::Command::Cancel(_)) = self {
            command.apply(state)?;
            return Ok(Response::State(snapshot(state)));
        }
        if !state.editor_enabled() {
            return Err(format!("Open a clip and wait for editor_ready. {}", state.status));
        }
        match self {
            Self::Editor(command) => command.apply(state)?,
            Self::Colour(command) => command.apply(state)?,
            Self::Corrections(command) => command.apply(state)?,
            Self::ExportSettings(command) => command.apply(state)?,
            Self::Seek(seconds) => {
                if !state.has_playback_controls() {
                    return Err("Seeking requires a video clip.".into());
                }
                let last = state.session.as_ref().unwrap().timeline_maximum();
                if seconds > last {
                    return Err(format!("The last frame is at {last} seconds."));
                }
                state.stop_playback();
                state.session.as_mut().unwrap().timeline = seconds;
                state.render_preview_now();
            }
            Self::Horizon(values) => {
                for (field, degrees) in state.session.as_mut().unwrap().horizon.iter_mut().zip(values) {
                    if let Some(value) = degrees {
                        field.set_angle(value, false);
                    }
                }
                state.schedule_preview();
            }
            Self::Export(path) => queue_export(state, path.as_deref())?,
            _ => unreachable!(),
        }
        Ok(Response::State(snapshot(state)))
    }
}

fn queue_export(state: &mut AppState, path: Option<&str>) -> Result<(), String> {
    let mut panel = state.export.clone();
    if let Some(path) = path {
        let path = Path::new(path);
        let parent = path
            .parent()
            .and_then(Path::to_str)
            .ok_or("Supply an output folder and file name.")?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("Supply an output file name.")?;
        panel.output_folder = parent.to_owned();
        panel.output_name = name.to_owned();
    }

    let output = panel.read_output_path()?;
    if path.is_some_and(|path| Path::new(path) != Path::new(&output)) {
        return Err(format!("Use the complete output path for the selected format: {output}"));
    }
    let source = &state.session.as_ref().ok_or("Open a clip before exporting.")?.media().path;
    if Path::new(&output).try_exists().map_err(|error| error.to_string())?
        && same_file::is_same_file(source, &output).map_err(|error| error.to_string())?
    {
        return Err("Choose an export path different from the source file.".into());
    }
    let previous = std::mem::replace(&mut state.export, panel);
    state.queue_export();
    if state.pending_export.is_none() {
        if let Some(message) = &state.export_notice {
            state.export = previous;
            return Err(message.clone());
        }
    }
    Ok(())
}

impl Request {
    pub fn handle(self, state: &mut AppState) {
        let _ = self.reply.send(self.action.apply(state));
    }
}

fn confirmation(state: &AppState) -> Option<&str> {
    state
        .close_question
        .as_ref()
        .or_else(|| state.pending_export.as_ref().and_then(|pending| pending.questions.first()))
        .or_else(|| state.batch.question())
        .map(|question| question.message.as_str())
}

fn snapshot(state: &AppState) -> Value {
    let clip = state.session.as_ref().map(|session| {
        let media = session.media();
        json!({
            "path":media.path, "width":media.width, "height":media.height, "still_image":media.is_still_image,
            "duration_seconds":media.duration.total_seconds(), "last_frame_seconds":session.timeline_maximum(),
            "frame_seconds":session.frame_seconds(), "trim":editor::trim(session), "calibration":editor::calibration(session, state.is_detecting()),
            "playhead_seconds":session.timeline, "horizon_degrees":{
                "pan":session.horizon[0].read().ok(), "tilt":session.horizon[1].read().ok(), "roll":session.horizon[2].read().ok()
            }, "output_path":state.export.read_output_path().ok()
        })
    });
    let jobs: Vec<_> = state
        .queue
        .jobs
        .iter()
        .map(|job| {
            json!({
                "id":job.id, "output_path":job.output_path, "status":job.status, "percent":job.percent, "can_cancel":job.can_cancel,
                "finished":!job.can_cancel && state.queue.active() != Some(job.id), "succeeded":job.is_complete,
                "error":job.failure_details
            })
        })
        .collect();
    json!({
        "clip":clip, "status":state.status, "opening":state.is_opening(), "reading_folder":state.library.is_reading_folder(),
        "editor_ready":!state.library.is_reading_folder() && state.editor_enabled(),
        "preview_ready":!state.library.is_reading_folder() && state.preview_ready(), "playing":state.is_playing(),
        "source_view":state.view.show_source, "preview_version":state.picture_version, "confirmation":confirmation(state),
        "library":{"folder":state.library.working_folder, "clip_count":state.library.clips.len()},
        "corrections":corrections::snapshot(state), "colour":colour::snapshot(state),
        "export_settings":export::snapshot(state), "export_jobs":jobs
    })
}

fn preview_png(image: &eframe::egui::ColorImage) -> Result<Vec<u8>, String> {
    let [width, height] = image.size;
    if width == 0 || height == 0 {
        return Err("The preview has no pixels.".into());
    }
    let longest = width.max(height);
    if longest <= 1024 {
        return preview::encode_png(&Picture::from_display(image));
    }
    let out_width = (width * 1024 / longest).max(1);
    let out_height = (height * 1024 / longest).max(1);
    let mut rgb = Vec::with_capacity(out_width * out_height * 3);
    for y in 0..out_height {
        let row = (y * height / out_height) * width;
        for x in 0..out_width {
            let pixel = image.pixels[row + x * width / out_width];
            rgb.extend_from_slice(&[pixel.r(), pixel.g(), pixel.b()]);
        }
    }
    preview::encode_png(&Picture {
        width: out_width,
        height: out_height,
        rgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::{session_for, test_folder};

    #[test]
    fn trim_edits_are_partial_and_atomic_and_clip_lists_are_paged() {
        let folder = test_folder("desktop-mcp-workflow");
        let (session, export) = session_for(&folder.join("clip.mp4"));
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        let run = |state: &mut AppState, name, args: Value| {
            let action = Action::parse(name, args.as_object().unwrap())?;
            let Response::State(value) = action.apply(state)? else {
                panic!("expected state")
            };
            Ok::<_, String>(value)
        };
        let edited = run(&mut state, "desktop_set_trim", json!({"start_seconds":2,"end_seconds":5})).unwrap();
        assert_eq!(edited["clip"]["trim"], json!({"start_seconds":2.0,"end_seconds":5.0}));
        assert!(run(&mut state, "desktop_set_trim", json!({"start_seconds":6})).is_err());
        assert!(run(&mut state, "desktop_set_trim", json!({"start_seconds":1,"end_seconds":12})).is_err());
        assert_eq!(snapshot(&state)["clip"]["trim"], edited["clip"]["trim"]);
        let partial = run(&mut state, "desktop_set_trim", json!({"end_seconds":null})).unwrap();
        assert_eq!(partial["clip"]["trim"], json!({"start_seconds":2.0,"end_seconds":null}));
        assert!(run(&mut state, "desktop_select_calibration", json!({"label":"no such lens"})).is_err());
        assert!(!partial["clip"]["calibration"]["choices"].as_array().unwrap().is_empty());
        for path in ["a.mp4", "b.jpg", "c.mov"] {
            state.library.clips.push(crate::library::FolderClip::new(path));
        }
        let page = run(&mut state, "desktop_list_clips", json!({"offset":1, "limit":1})).unwrap();
        assert_eq!(page["clips"][0]["path"], "b.jpg");
        assert_eq!(page["next_offset"], 2);
        let page = run(&mut state, "desktop_list_clips", json!({"offset":2})).unwrap();
        assert_eq!(page["next_offset"], Value::Null);
        assert!(run(&mut state, "desktop_list_clips", json!({"limit":0})).is_err());
        state.library.folder_job = Some((1, doublefish_core::CancellationTokenSource::new()));
        assert_eq!(snapshot(&state)["editor_ready"], false);
        assert_eq!(snapshot(&state)["preview_ready"], false);
        assert!(run(&mut state, "desktop_list_clips", json!({})).is_err());
        assert!(Action::parse(
            "desktop_state",
            json!({"wait_for":"preview_ready","timeout_ms":30001}).as_object().unwrap()
        )
        .is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn desk_tools_use_the_same_clip_and_respect_export_confirmations() {
        let folder = test_folder("desktop-mcp");
        let (session, export) = session_for(&folder.join("clip.mp4"));
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        let args = json!({"roll":4.5});
        let action = Action::parse("desktop_set_horizon", args.as_object().unwrap()).unwrap();
        let (reply, result) = channel();
        state.jobs.emitter.emit(AppEvent::Desktop(Request { action, reply }));
        state.handle_events();
        let Response::State(data) = result.recv().unwrap().unwrap() else {
            panic!("expected state")
        };
        assert_eq!(data["clip"]["horizon_degrees"], json!({"pan":0.0, "tilt":0.0, "roll":4.5}));
        assert_eq!(state.session.as_ref().unwrap().horizon[2].read().unwrap(), 4.5);
        assert!(state.preview_due_in().is_some());

        assert!(Action::Seek(200.0).apply(&mut state).is_err());
        assert!(Action::Preview.apply(&mut state).is_err());
        let original_output = state.export.read_output_path().unwrap();
        let source = folder.join("clip.mp4");
        let alias = folder.join("alias.mp4");
        std::fs::hard_link(&source, &alias).unwrap();
        assert!(queue_export(&mut state, alias.to_str()).is_err());
        assert!(queue_export(&mut state, folder.join("bad.mov").to_str()).is_err());
        assert_eq!(state.export.read_output_path().unwrap(), original_output);
        let destination = folder.join("edited.mp4");
        Action::Export(Some(destination.to_str().unwrap().into()))
            .apply(&mut state)
            .unwrap();
        assert_eq!(Path::new(&state.export.read_output_path().unwrap()), destination);
        assert!(confirmation(&state).is_some());
        assert!(Action::Horizon([Some(8.0), None, None]).apply(&mut state).is_err());
        assert_eq!(state.session.as_ref().unwrap().horizon[0].read().unwrap(), 0.0);
        assert!(state.queue.jobs.is_empty());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn preview_images_are_bounded_and_keep_the_display_colours() {
        let colour = eframe::egui::Color32::from_rgb(12, 45, 80);
        let image = eframe::egui::ColorImage::filled([4, 2048], colour);
        let decoded = preview::decode_png(&preview_png(&image).unwrap()).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 1024));
        assert!(decoded.rgb.chunks_exact(3).all(|pixel| pixel == [12, 45, 80]));
    }
}
