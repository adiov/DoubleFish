//! Session-owned background exports, using the same request builder as `doublefish convert`.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use doublefish_core::api::{ConversionSettings, ExportProgress, ExportResult, ExportStage};
use doublefish_core::ffmpeg::exporter;
use doublefish_core::CancellationTokenSource;
use serde_json::{json, Map, Value};

use super::media::{conversion_arguments, conversion_properties, data_result, existing_input};
use crate::commands::convert_command;
use crate::CliError;

const HISTORY_LIMIT: usize = 32;
const CODECS: &[&str] = &["h264", "h265", "h265-nvenc", "prores", "dpx"];
const LAYOUTS: &[&str] = &["3d180", "3d360", "2d180", "2d360", "3d-theater", "2d-theater"];

struct Job {
    id: u64,
    output_path: String,
    cancellation: CancellationTokenSource,
    progress: Arc<Mutex<Option<ExportProgress>>>,
    worker: JoinHandle<crate::Result<ExportResult>>,
}

impl Job {
    fn status(&self) -> Value {
        let progress = self.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let progress = progress.as_ref().map(|report| {
            let stage = match report.stage {
                ExportStage::Encoding => "encoding",
                ExportStage::WritingMetadata => "writing_metadata",
                ExportStage::Done => "done",
            };
            json!({"stage": stage, "fraction": report.fraction, "frames_done": report.frames_done,
                "total_frames": report.total_frames, "eta_seconds": report.eta.map(|eta| eta.total_seconds())})
        });
        json!({
            "job_id": self.id, "output_path": self.output_path, "progress": progress,
            "state": if self.cancellation.is_cancellation_requested() { "cancelling" } else { "running" }
        })
    }

    fn finish(self) -> Value {
        let mut status = json!({"job_id": self.id, "output_path": self.output_path});
        match self.worker.join() {
            Ok(Ok(result)) => {
                status["state"] = json!("succeeded");
                status["frames_written"] = json!(result.frames_written);
                status["file_size_bytes"] = json!(result.file_size_bytes);
                status["elapsed_seconds"] = json!(result.elapsed.total_seconds());
            }
            Ok(Err(CliError::Cancelled)) => status["state"] = json!("cancelled"),
            Ok(Err(error)) => {
                status["state"] = json!("failed");
                status["error"] = json!(error.to_string());
                if let CliError::FFmpegFailed { error_output, .. } = error {
                    if !error_output.trim().is_empty() {
                        status["encoder_log"] = json!(error_output.trim());
                    }
                }
            }
            Err(_) => {
                status["state"] = json!("failed");
                status["error"] = json!("The export worker stopped unexpectedly.");
            }
        }
        status
    }
}

pub(super) struct Exports {
    next_id: u64,
    active: Option<Job>,
    history: VecDeque<(u64, Value)>,
}

impl Exports {
    pub(super) fn new() -> Self {
        Self { next_id: 1, active: None, history: VecDeque::new() }
    }

    pub(super) fn tools() -> Vec<Value> {
        let mut properties = json!({
            "input_path": {"type": "string", "description": "Absolute path to the source clip."},
            "output_path": {"type": "string", "description": "New absolute output path in an existing folder. Use .mp4 or .mov for H.264/H.265, .mov for ProRes, or a new directory for DPX."},
            "codec": {"type": "string", "enum": CODECS, "description": "Video codec. Defaults to software H.265. h265-nvenc selects hardware HEVC on Windows or macOS."},
            "layout": {"type": "string", "enum": LAYOUTS, "description": "Output layout. Defaults to 3d180 for a dual-fisheye source and 2d180 for a single fisheye."},
            "eye_size": {"type": "integer", "minimum": ConversionSettings::MIN_OUTPUT_EYE_SIZE_PIXELS, "maximum": ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS, "multipleOf": 2, "description": "Output pixels per eye. Omit for the recommended size."},
            "trim_start_seconds": {"type": "number", "minimum": 0, "description": "Inclusive start time in seconds from the beginning of the clip."},
            "trim_end_seconds": {"type": "number", "exclusiveMinimum": 0, "description": "Exclusive end time in seconds from the beginning of the clip."}
        });
        properties.as_object_mut().unwrap().extend(conversion_properties());
        let job_schema = json!({"type": "object", "properties": {
            "job_id": {"type": "integer", "minimum": 1, "description": "Job ID returned by start_export in this server session."}
        }, "required": ["job_id"], "additionalProperties": false});
        vec![
            json!({"name": "start_export",
                "description": "Start a background render with DoubleFish CLI defaults. One job can run at a time in this server. Existing output paths are refused. Poll get_export_status with the returned job_id. Closing the server cancels its active export.",
                "inputSchema": {"type": "object", "properties": properties, "required": ["input_path","output_path"], "additionalProperties": false},
                "annotations": {"readOnlyHint": false, "destructiveHint": false, "openWorldHint": false}}),
            json!({"name": "get_export_status",
                "description": "Get progress or the final outcome for a job. Terminal states are succeeded, failed and cancelled. Keeps the 32 most recent completed jobs in this server session.",
                "inputSchema": job_schema, "annotations": {"readOnlyHint": true, "openWorldHint": false}}),
            json!({"name": "cancel_export",
                "description": "Request cancellation of an export and return its current state. Poll get_export_status until it reaches a terminal state.",
                "inputSchema": job_schema, "annotations": {"readOnlyHint": false, "idempotentHint": true, "openWorldHint": false}}),
        ]
    }

    pub(super) fn call(&mut self, name: &str, arguments: &Map<String, Value>) -> Result<Value, String> {
        if let Some(job) = self.active.take_if(|job| job.worker.is_finished()) {
            if self.history.len() == HISTORY_LIMIT {
                self.history.pop_front();
            }
            self.history.push_back((job.id, job.finish()));
        }
        if name == "start_export" {
            return self.start(arguments).map(data_result);
        }
        if !matches!(name, "get_export_status" | "cancel_export") {
            return Err(format!("Unknown export tool '{name}'."));
        }
        let id = arguments
            .get("job_id")
            .and_then(Value::as_u64)
            .filter(|id| *id > 0)
            .ok_or("job_id must be a positive integer from start_export.")?;
        if let Some(job) = self.active.as_ref().filter(|job| job.id == id) {
            if name == "cancel_export" {
                job.cancellation.cancel();
            }
            return Ok(data_result(job.status()));
        }
        self.history
            .iter()
            .find(|(job_id, _)| *job_id == id)
            .map(|(_, status)| data_result(status.clone()))
            .ok_or_else(|| format!("No export with job_id {id} is available in this server session."))
    }

    fn start(&mut self, arguments: &Map<String, Value>) -> Result<Value, String> {
        if let Some(job) = &self.active {
            return Err(format!("Export {} is active. Check get_export_status before starting another.", job.id));
        }
        let (options, output_path) = export_options(arguments)?;
        let cancellation = CancellationTokenSource::new();
        let token = cancellation.token();
        let progress = Arc::new(Mutex::new(None));
        let worker_progress = Arc::clone(&progress);
        let worker = thread::Builder::new()
            .name("doublefish-mcp-export".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                let (request, _) = convert_command::build_request(&options, &token)?;
                let mut report = |value: &ExportProgress| {
                    *worker_progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(value.clone());
                };
                Ok(exporter::run(&request, Some(&mut report), &token)?)
            })
            .map_err(|error| format!("Could not start the export worker: {error}"))?;
        let job = Job { id: self.next_id, output_path, cancellation, progress, worker };
        self.next_id += 1;
        let status = job.status();
        self.active = Some(job);
        Ok(status)
    }
}

impl Drop for Exports {
    fn drop(&mut self) {
        if let Some(job) = self.active.take() {
            job.cancellation.cancel();
            let _ = job.worker.join();
        }
    }
}

fn export_options(arguments: &Map<String, Value>) -> Result<(Vec<String>, String), String> {
    let input = existing_input(arguments)?;
    let output = arguments
        .get("output_path")
        .and_then(Value::as_str)
        .ok_or("output_path must be the absolute path for a new output.")?;
    let path = Path::new(output);
    if !path.is_absolute() || !path.parent().is_some_and(Path::is_dir) {
        return Err("output_path must be an absolute path in an existing directory.".into());
    }
    match std::fs::symlink_metadata(path) {
        Ok(_) => return Err(format!("Output path already exists: {output}")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Could not check the output path: {error}")),
    }
    let mut options = vec![input.to_owned(), output.to_owned()];
    options.extend(conversion_arguments(arguments)?);
    for (field, allowed) in [("codec", CODECS), ("layout", LAYOUTS)] {
        if let Some(value) = arguments.get(field) {
            let value = value
                .as_str()
                .filter(|value| allowed.contains(value))
                .ok_or_else(|| format!("{field} must be one of {}.", allowed.join(", ")))?;
            options.push(format!("--{field}={value}"));
        }
    }
    if let Some(size) = arguments.get("eye_size") {
        let min = i64::from(ConversionSettings::MIN_OUTPUT_EYE_SIZE_PIXELS);
        let max = i64::from(ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS);
        let size = size
            .as_i64()
            .filter(|size| (min..=max).contains(size) && size % 2 == 0)
            .ok_or_else(|| format!("eye_size must be an even integer between {min} and {max}."))?;
        options.push(format!("--eye-size={size}"));
    }
    let mut start = 0.0;
    for (field, option) in [("trim_start_seconds", "in"), ("trim_end_seconds", "out")] {
        if let Some(seconds) = arguments.get(field) {
            let seconds = seconds
                .as_f64()
                .filter(|s| *s >= 0.0 && doublefish_core::TimeSpan::try_from_seconds(*s).is_some())
                .ok_or_else(|| format!("{field} must be a non-negative number of seconds."))?;
            if option == "in" {
                start = seconds;
            } else if seconds <= start {
                return Err("trim_end_seconds must be later than trim_start_seconds.".into());
            }
            // JSON can encode negative zero. The CLI time parser expects unsigned decimal seconds.
            options.push(format!("--{option}={}", seconds.abs()));
        }
    }
    Ok((options, output.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_cancelled_job_reaches_and_keeps_its_terminal_status() {
        let mut exports = Exports::new();
        let cancellation = CancellationTokenSource::new();
        let token = cancellation.token();
        let (release, wait) = mpsc::channel();
        exports.active = Some(Job {
            id: 8,
            output_path: "out.mp4".into(),
            cancellation,
            progress: Default::default(),
            worker: thread::spawn(move || {
                wait.recv().unwrap();
                assert!(token.is_cancellation_requested());
                Err(CliError::Cancelled)
            }),
        });
        let id = json!({"job_id": 8});
        let id = id.as_object().unwrap();
        assert!(exports.call("start_export", &Map::new()).unwrap_err().contains("8 is active"));
        assert_eq!(exports.call("cancel_export", id).unwrap()["structuredContent"]["state"], "cancelling");
        release.send(()).unwrap();
        while !exports.active.as_ref().unwrap().worker.is_finished() {
            thread::yield_now();
        }
        assert_eq!(exports.call("get_export_status", id).unwrap()["structuredContent"]["state"], "cancelled");
        assert_eq!(exports.call("cancel_export", id).unwrap()["structuredContent"]["state"], "cancelled");
        let other_id = json!({"job_id": 9});
        assert!(exports.call("cancel_export", other_id.as_object().unwrap()).is_err());
    }

    #[test]
    fn rejects_an_existing_output_before_starting_a_worker() {
        let existing = std::env::current_exe().unwrap();
        let arguments = json!({"input_path": existing, "output_path": existing});
        let mut exports = Exports::new();
        assert!(exports.call("start_export", arguments.as_object().unwrap()).unwrap_err().contains("already exists"));
        assert!(exports.active.is_none());
    }
}
