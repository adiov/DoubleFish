//! Port of `src/DoubleFish.App/ExportJob.cs`, `ExportStorageEstimate.cs` and the queue part of
//! `MainWindow.xaml.cs` (`EnqueueExports`, `ProcessQueueAsync`, `CancelJob`, `UpdateJobProgress`,
//! `ValidateExportPaths`).
//!
//! The queue is a plain state machine: the window asks it for the next job, runs that job on a
//! worker thread, and feeds progress and the outcome back. Nothing here starts a thread, so the
//! rules can be tested directly.

use doublefish_core::api::{
    AudioMode, ExportProgress, ExportRequest, ExportStage, MediaInfo, ProjectionMode, RateControlMode, VideoCodec,
};
use doublefish_core::ffmpeg::still_image_exporter::{self, StillImageExportRequest};
use doublefish_core::ffmpeg::{dpx_storage, exporter};
use doublefish_core::timing::source_timecode_readout;
use doublefish_core::{CancellationToken, CancellationTokenSource, TimeSpan};

use crate::clip::{file_name, parent_folder};
use crate::field_values::{format_count, format_decimals};

/// What a job runs.
#[derive(Clone, Debug)]
pub enum ExportWork {
    Video(Box<ExportRequest>),
    Still(Box<StillImageExportRequest>),
}

/// How a job ended.
#[derive(Clone, Debug, PartialEq)]
pub enum JobOutcome {
    Completed,
    Cancelled,
    /// `ExportNotFinalizedException`.
    NotFinalized { message: String, kept_file_path: String },
    Failed { message: String, details: Option<String> },
}

impl ExportWork {
    /// Runs the export on the calling thread (a worker thread of the window, or the smoke run).
    pub fn run(&self, progress: &mut (dyn FnMut(&ExportProgress) + Send), cancellation: &CancellationToken) -> JobOutcome {
        let result = match self {
            ExportWork::Video(request) => exporter::run(request, Some(progress), cancellation).map(|_| ()),
            ExportWork::Still(request) => still_image_exporter::run(request, cancellation),
        };
        match result {
            Ok(()) => JobOutcome::Completed,
            Err(error) if error.is_cancelled() || cancellation.is_cancellation_requested() => JobOutcome::Cancelled,
            Err(doublefish_core::ffmpeg::Error::Api(doublefish_core::api::Error::ExportNotFinalized {
                message,
                kept_file_path,
                ..
            })) => JobOutcome::NotFinalized { message, kept_file_path },
            Err(error) => JobOutcome::Failed {
                details: error.as_ffmpeg_failed().map(|(_, _, output)| output.to_owned()),
                message: error.to_string(),
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportJob {
    pub id: u64,
    pub input_path: String,
    pub output_path: String,
    pub status: String,
    pub percent: f64,
    pub can_cancel: bool,
    pub is_complete: bool,
    pub failure_details: Option<String>,
    pub estimated_bytes: Option<i64>,
    pub is_sequence: bool,
    pub work: ExportWork,
}

impl ExportJob {
    pub fn new(input_path: &str, output_path: &str, work: ExportWork, estimated_bytes: Option<i64>, is_sequence: bool) -> ExportJob {
        ExportJob {
            id: 0,
            input_path: input_path.to_owned(),
            output_path: output_path.to_owned(),
            status: "Waiting".to_owned(),
            percent: 0.0,
            can_cancel: true,
            is_complete: false,
            failure_details: None,
            estimated_bytes,
            is_sequence,
            work,
        }
    }

    pub fn open_label(&self) -> &'static str {
        if self.is_sequence { "Open sequence folder" } else { "Open file" }
    }

    pub fn file_name(&self) -> String {
        file_name(&self.output_path)
    }

    /// The tooltip of the row.
    pub fn description(&self) -> String {
        match &self.failure_details {
            None => format!("{}\n{}", self.input_path, self.output_path),
            Some(details) => format!("{}\n{}\n\n{details}", self.input_path, self.output_path),
        }
    }
}

/// A job handed to a worker thread.
pub struct StartedJob {
    pub id: u64,
    pub work: ExportWork,
    pub cancellation: CancellationToken,
}

#[derive(Default)]
pub struct ExportQueue {
    pub jobs: Vec<ExportJob>,
    active: Option<u64>,
    active_cancellation: Option<CancellationTokenSource>,
    next_id: u64,
}

fn paths_match(first: &str, second: &str) -> bool {
    first.eq_ignore_ascii_case(second)
}

impl ExportQueue {
    pub fn active(&self) -> Option<u64> {
        self.active
    }

    pub fn job(&self, id: u64) -> Option<&ExportJob> {
        self.jobs.iter().find(|job| job.id == id)
    }

    fn job_mut(&mut self, id: u64) -> Option<&mut ExportJob> {
        self.jobs.iter_mut().find(|job| job.id == id)
    }

    /// True while a job runs or waits: the button reads "Queue export" and the tools are read-only.
    pub fn is_busy(&self) -> bool {
        self.active.is_some() || self.jobs.iter().any(|job| job.can_cancel)
    }

    /// `ValidateExportPaths`.
    pub fn validate_paths(&self, input_path: &str, output_path: &str) -> Result<(), String> {
        if paths_match(input_path, output_path) {
            return Err("Choose an export path different from the source file.".to_owned());
        }
        for job in self.jobs.iter().filter(|job| job.can_cancel || self.active == Some(job.id)) {
            if paths_match(&job.output_path, output_path) {
                return Err("An export is already queued for that destination.".to_owned());
            }
            if paths_match(&job.input_path, output_path) || paths_match(&job.output_path, input_path) {
                return Err("That file is also in use by another export. Wait for it to finish.".to_owned());
            }
        }
        Ok(())
    }

    /// Adds jobs at the end; returns the id of the last one (the row to select).
    pub fn enqueue(&mut self, jobs: Vec<ExportJob>) -> Option<u64> {
        let mut last = None;
        for mut job in jobs {
            self.next_id += 1;
            job.id = self.next_id;
            last = Some(job.id);
            self.jobs.push(job);
        }
        last
    }

    /// The next waiting job, marked as running; `None` while one runs or when none waits.
    pub fn start_next(&mut self) -> Option<StartedJob> {
        if self.active.is_some() {
            return None;
        }
        let job = self.jobs.iter_mut().find(|job| job.can_cancel)?;
        job.status = "Exporting".to_owned();
        let source = CancellationTokenSource::new();
        let started = StartedJob { id: job.id, work: job.work.clone(), cancellation: source.token() };
        self.active = Some(job.id);
        self.active_cancellation = Some(source);
        Some(started)
    }

    /// `UpdateJobProgress`, for the running job only.
    pub fn progress(&mut self, id: u64, update: &ExportProgress) {
        if self.active != Some(id) {
            return;
        }
        let Some(job) = self.job_mut(id).filter(|job| job.can_cancel) else { return };
        job.percent = job.percent.max((update.fraction * 100.0).clamp(0.0, 100.0));
        job.status = match update.stage {
            ExportStage::WritingMetadata => "Writing metadata".to_owned(),
            ExportStage::Done => "Complete".to_owned(),
            ExportStage::Encoding => {
                let done = format_count(update.frames_done);
                let mut status = if update.total_frames > 0 {
                    format!("Exporting · {done} / {} frames", format_count(update.total_frames))
                } else {
                    format!("Exporting · {done} frames")
                };
                if update.fps.is_finite() && update.fps > 0.0 {
                    status.push_str(&format!(" · {} fps", format_decimals(update.fps, 2)));
                }
                if let Some(eta) = update.eta.filter(|eta| *eta >= TimeSpan::ZERO) {
                    let seconds = eta.total_seconds().ceil() as u64;
                    status.push_str(&format!(" · ETA {:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60));
                }
                status
            }
        };
    }

    /// Records how the running job ended. Returns a line for the status bar, when there is one.
    pub fn finish(&mut self, id: u64, outcome: JobOutcome) -> Option<String> {
        if self.active != Some(id) {
            return None;
        }
        self.active = None;
        self.active_cancellation = None;
        let job = self.job_mut(id)?;
        job.can_cancel = false;
        match outcome {
            JobOutcome::Completed => {
                job.percent = 100.0;
                job.status = "Complete".to_owned();
                job.is_complete = true;
                None
            }
            JobOutcome::Cancelled => {
                job.status = "Cancelled".to_owned();
                None
            }
            JobOutcome::NotFinalized { message, kept_file_path } => {
                job.status = "Encoded file kept · finalization failed".to_owned();
                job.failure_details = Some(format!("{message}\n{kept_file_path}"));
                Some(format!("Encoded file kept at {kept_file_path}"))
            }
            JobOutcome::Failed { message, details } => {
                job.status = format!("Failed · {message}");
                job.failure_details = details;
                None
            }
        }
    }

    /// `CancelJob`: a waiting job is cancelled at once, the running one is asked to stop.
    pub fn cancel(&mut self, id: u64) {
        let active = self.active == Some(id);
        let Some(job) = self.job_mut(id).filter(|job| job.can_cancel) else { return };
        job.can_cancel = false;
        if active {
            job.status = "Cancelling…".to_owned();
            if let Some(source) = &self.active_cancellation {
                source.cancel();
            }
        } else {
            job.status = "Cancelled".to_owned();
        }
    }

    /// Closing the window: every waiting job is cancelled and the running one is asked to stop.
    pub fn cancel_all(&mut self) {
        let ids: Vec<u64> = self.jobs.iter().filter(|job| job.can_cancel).map(|job| job.id).collect();
        for id in ids {
            self.cancel(id);
        }
    }
}

/// `ExportStorageEstimate.ForTargetRate`: the bytes a target-bitrate Precise MP4 export needs.
pub fn estimate_for_target_rate(request: &ExportRequest, source: &MediaInfo) -> Option<i64> {
    let encoder = &request.encoder;
    let is_mp4 = std::path::Path::new(&request.output_path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mp4"));
    if encoder.rate_control != RateControlMode::TargetBitrate
        || !matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H265Nvenc)
        || encoder.video_bitrate_kbps <= 0
        || request.settings.projection != ProjectionMode::Precise
        || !is_mp4
        || source.video_start_time != TimeSpan::ZERO
    {
        return None;
    }

    // The frames of the trim: the same count `SourceTimecodeReadout.SelectedFrames` makes (it
    // answers `None` unless the frame count and one valid frame rate are known).
    let (_, frames) = source_timecode_readout::selected_frames(source, &request.settings.trim).ok()??;
    if frames <= 0 {
        return None;
    }

    let mut bitrate = i128::from(encoder.video_bitrate_kbps);
    if source.has_audio && encoder.audio == AudioMode::Aac {
        bitrate += i128::from(encoder.audio_bitrate_kbps);
    }
    let total = i128::from(frames) * i128::from(source.frame_rate.denominator) * bitrate * 125;
    let numerator = i128::from(source.frame_rate.numerator);
    i64::try_from((total + numerator - 1) / numerator).ok()
}

/// `ExportStorageEstimate.WarnIfShort`, with the free space of the destination read by `available_bytes`.
pub fn warn_if_short_with(jobs: &[ExportJob], available_bytes: impl Fn(&str) -> Option<u64>) -> Option<String> {
    let mut estimated: u128 = 0;
    let mut directory: Option<String> = None;
    for job in jobs {
        let Some(size) = job.estimated_bytes else { continue };
        let destination = parent_folder(&job.output_path).unwrap_or_default();
        match &directory {
            None => directory = Some(destination),
            Some(first) if !first.eq_ignore_ascii_case(&destination) => return None,
            Some(_) => {}
        }
        estimated += size.max(0) as u128;
    }

    let directory = directory?;
    if estimated == 0 {
        return None;
    }
    let available = available_bytes(&directory)?;
    if estimated <= u128::from(available) {
        return None;
    }
    const GIBIBYTE: f64 = 1024.0 * 1024.0 * 1024.0;
    Some(format!(
        "Estimated size for the selected target-rate exports is {:.2} GiB. The destination has {:.2} GiB available. Actual output sizes can vary.",
        estimated as f64 / GIBIBYTE,
        available as f64 / GIBIBYTE
    ))
}

pub fn warn_if_short(jobs: &[ExportJob]) -> Option<String> {
    warn_if_short_with(jobs, dpx_storage::get_available_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doublefish_core::api::{ConversionSettings, EncoderOptions, Rational, TrimRange};

    fn request(output: &str) -> ExportRequest {
        ExportRequest::new("C:\\in\\a.mp4", output, ConversionSettings::default(), EncoderOptions::default())
    }

    fn job(input: &str, output: &str) -> ExportJob {
        let mut work = request(output);
        work.input_path = input.to_owned();
        ExportJob::new(input, output, ExportWork::Video(Box::new(work)), None, false)
    }

    fn progress(stage: ExportStage, fraction: f64, done: i64, total: i64) -> ExportProgress {
        ExportProgress { stage, fraction, frames_done: done, total_frames: total, fps: 0.0, elapsed: TimeSpan::ZERO, eta: None }
    }

    #[test]
    fn jobs_run_one_at_a_time_in_order() {
        let mut queue = ExportQueue::default();
        assert!(!queue.is_busy());
        assert!(queue.start_next().is_none());
        let last = queue.enqueue(vec![job("a", "x"), job("b", "y")]);
        assert_eq!(last, Some(2));
        assert!(queue.is_busy());

        let first = queue.start_next().unwrap();
        assert_eq!(first.id, 1);
        assert_eq!(queue.job(1).unwrap().status, "Exporting");
        assert_eq!(queue.job(2).unwrap().status, "Waiting");
        assert!(queue.start_next().is_none(), "one job at a time");

        assert_eq!(queue.finish(1, JobOutcome::Completed), None);
        let done = queue.job(1).unwrap();
        assert_eq!((done.status.as_str(), done.percent, done.is_complete, done.can_cancel), ("Complete", 100.0, true, false));

        let second = queue.start_next().unwrap();
        assert_eq!(second.id, 2);
        queue.finish(2, JobOutcome::Completed);
        assert!(!queue.is_busy());
        assert!(queue.start_next().is_none());
    }

    #[test]
    fn progress_never_goes_back_and_names_the_stage() {
        let mut queue = ExportQueue::default();
        queue.enqueue(vec![job("a", "x"), job("b", "y")]);
        let started = queue.start_next().unwrap();
        queue.progress(started.id, &progress(ExportStage::Encoding, 0.5, 1500, 3000));
        assert_eq!(queue.job(1).unwrap().status, "Exporting · 1,500 / 3,000 frames");
        assert_eq!(queue.job(1).unwrap().percent, 50.0);
        let update = ExportProgress {
            fps: 12.345,
            eta: Some(TimeSpan::from_seconds(121.25)),
            ..progress(ExportStage::Encoding, 0.5, 1500, 3000)
        };
        queue.progress(started.id, &update);
        assert_eq!(queue.job(1).unwrap().status, "Exporting · 1,500 / 3,000 frames · 12.35 fps · ETA 00:02:02");
        queue.progress(started.id, &progress(ExportStage::Encoding, 0.25, 20, 0));
        assert_eq!(queue.job(1).unwrap().status, "Exporting · 20 frames");
        assert_eq!(queue.job(1).unwrap().percent, 50.0);
        queue.progress(started.id, &progress(ExportStage::WritingMetadata, 2.0, 3000, 3000));
        assert_eq!(queue.job(1).unwrap().status, "Writing metadata");
        assert_eq!(queue.job(1).unwrap().percent, 100.0);
        // Progress of a job that is not running is ignored.
        queue.progress(2, &progress(ExportStage::Encoding, 0.9, 1, 2));
        assert_eq!(queue.job(2).unwrap().status, "Waiting");
    }

    #[test]
    fn cancelling_a_waiting_job_skips_it_and_the_running_job_is_asked_to_stop() {
        let mut queue = ExportQueue::default();
        queue.enqueue(vec![job("a", "x"), job("b", "y"), job("c", "z")]);
        let started = queue.start_next().unwrap();
        queue.cancel(2);
        assert_eq!(queue.job(2).unwrap().status, "Cancelled");
        assert!(!started.cancellation.is_cancellation_requested());

        queue.cancel(1);
        assert_eq!(queue.job(1).unwrap().status, "Cancelling…");
        assert!(started.cancellation.is_cancellation_requested());
        // Late progress does not overwrite "Cancelling…".
        queue.progress(1, &progress(ExportStage::Encoding, 0.9, 9, 10));
        assert_eq!(queue.job(1).unwrap().status, "Cancelling…");
        queue.finish(1, JobOutcome::Cancelled);
        assert_eq!(queue.job(1).unwrap().status, "Cancelled");

        assert_eq!(queue.start_next().unwrap().id, 3, "the cancelled waiting job is skipped");
        queue.cancel(2);
        assert_eq!(queue.job(2).unwrap().status, "Cancelled", "cancelling twice changes nothing");
    }

    #[test]
    fn failures_keep_their_details() {
        let mut queue = ExportQueue::default();
        queue.enqueue(vec![job("a", "x"), job("b", "y")]);
        let id = queue.start_next().unwrap().id;
        queue.finish(id, JobOutcome::Failed { message: "FFmpeg failed.".into(), details: Some("stderr tail".into()) });
        let failed = queue.job(id).unwrap();
        assert_eq!(failed.status, "Failed · FFmpeg failed.");
        assert_eq!(failed.description(), "a\nx\n\nstderr tail");
        assert!(!failed.is_complete);

        let id = queue.start_next().unwrap().id;
        let line = queue.finish(id, JobOutcome::NotFinalized { message: "Locked.".into(), kept_file_path: "y.partial-1".into() });
        assert_eq!(line.as_deref(), Some("Encoded file kept at y.partial-1"));
        assert_eq!(queue.job(id).unwrap().status, "Encoded file kept · finalization failed");
        assert!(!queue.is_busy());
    }

    #[test]
    fn cancel_all_stops_everything() {
        let mut queue = ExportQueue::default();
        queue.enqueue(vec![job("a", "x"), job("b", "y")]);
        let started = queue.start_next().unwrap();
        queue.cancel_all();
        assert!(started.cancellation.is_cancellation_requested());
        assert_eq!(queue.job(2).unwrap().status, "Cancelled");
        queue.finish(1, JobOutcome::Cancelled);
        assert!(!queue.is_busy());
    }

    #[test]
    fn paths_in_use_are_refused() {
        let mut queue = ExportQueue::default();
        assert_eq!(queue.validate_paths("C:\\a.mp4", "c:\\A.MP4").unwrap_err(), "Choose an export path different from the source file.");
        queue.enqueue(vec![job("C:\\a.mp4", "C:\\out.mp4")]);
        assert_eq!(queue.validate_paths("C:\\b.mp4", "C:\\OUT.mp4").unwrap_err(), "An export is already queued for that destination.");
        assert_eq!(
            queue.validate_paths("C:\\out.mp4", "C:\\c.mp4").unwrap_err(),
            "That file is also in use by another export. Wait for it to finish."
        );
        assert_eq!(
            queue.validate_paths("C:\\b.mp4", "C:\\a.mp4").unwrap_err(),
            "That file is also in use by another export. Wait for it to finish."
        );
        let id = queue.start_next().unwrap().id;
        assert!(queue.validate_paths("C:\\b.mp4", "C:\\out.mp4").is_err(), "the running job still owns its paths");
        queue.finish(id, JobOutcome::Completed);
        assert_eq!(queue.validate_paths("C:\\b.mp4", "C:\\out.mp4"), Ok(()));
    }

    fn estimate_source() -> MediaInfo {
        MediaInfo {
            path: "C:\\in\\a.mp4".into(),
            frame_rate: Rational::new(30000, 1001),
            reported_video_frame_count: Some(300),
            has_matching_video_frame_rates: true,
            has_audio: true,
            duration: TimeSpan::from_seconds(10.01),
            ..MediaInfo::default()
        }
    }

    fn target_rate_request() -> ExportRequest {
        let mut request = request("D:\\out\\a.mp4");
        request.settings.projection = ProjectionMode::Precise;
        request.encoder.rate_control = RateControlMode::TargetBitrate;
        request.encoder.video_bitrate_kbps = 80_000;
        request.encoder.audio = AudioMode::Aac;
        request.encoder.audio_bitrate_kbps = 192;
        request
    }

    #[test]
    fn storage_estimate_counts_frames_times_rate() {
        let source = estimate_source();
        let request = target_rate_request();
        // 300 frames * 1001/30000 s * (80000 + 192) kbit/s * 125 bytes/kbit, rounded up.
        assert_eq!(estimate_for_target_rate(&request, &source), Some((300_i64 * 1001 * 80_192 * 125 + 29_999) / 30_000));

        let mut copy_audio = request.clone();
        copy_audio.encoder.audio = AudioMode::Copy;
        assert_eq!(estimate_for_target_rate(&copy_audio, &source), Some((300_i64 * 1001 * 80_000 * 125 + 29_999) / 30_000));

        let mut trimmed = request.clone();
        trimmed.settings.trim = TrimRange::new(Some(TimeSpan::from_seconds(1.001)), Some(TimeSpan::from_seconds(2.002)));
        assert_eq!(estimate_for_target_rate(&trimmed, &source), Some((30_i64 * 1001 * 80_192 * 125 + 29_999) / 30_000));
    }

    #[test]
    fn storage_estimate_needs_a_target_rate_precise_mp4_with_known_frames() {
        let source = estimate_source();
        let request = target_rate_request();
        let mut quality = request.clone();
        quality.encoder.rate_control = RateControlMode::ConstantQuality;
        assert_eq!(estimate_for_target_rate(&quality, &source), None);
        let mut fast = request.clone();
        fast.settings.projection = ProjectionMode::Fast;
        assert_eq!(estimate_for_target_rate(&fast, &source), None);
        let mut mov = request.clone();
        mov.output_path = "D:\\out\\a.mov".into();
        assert_eq!(estimate_for_target_rate(&mov, &source), None);
        let mut prores = request.clone();
        prores.encoder.codec = VideoCodec::ProRes422HQ;
        assert_eq!(estimate_for_target_rate(&prores, &source), None);
        let unknown = MediaInfo { reported_video_frame_count: None, ..source.clone() };
        assert_eq!(estimate_for_target_rate(&request, &unknown), None);
        let variable = MediaInfo { has_matching_video_frame_rates: false, ..source.clone() };
        assert_eq!(estimate_for_target_rate(&request, &variable), None);
        let late = MediaInfo { video_start_time: TimeSpan::from_seconds(0.5), ..source };
        assert_eq!(estimate_for_target_rate(&request, &late), None);
    }

    /// A path of this system on the named volume: `D:\out\a.mp4` on Windows, `/Volumes/D/out/a.mp4` elsewhere.
    /// (`Path` knows only its own system's separators, so a Windows path is one name on macOS.)
    fn on_volume(volume: &str, parts: &[&str]) -> String {
        let mut path = std::path::PathBuf::from(if cfg!(windows) { format!("{volume}:\\") } else { format!("/Volumes/{volume}") });
        path.extend(parts);
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn short_space_warning_adds_the_jobs_of_one_folder() {
        const GIBIBYTE: i64 = 1024 * 1024 * 1024;
        let mut first = job("a", &on_volume("D", &["out", "a.mp4"]));
        first.estimated_bytes = Some(3 * GIBIBYTE);
        let mut second = job("b", &on_volume("d", &["OUT", "b.mp4"]));
        second.estimated_bytes = Some(2 * GIBIBYTE);
        let unknown = job("c", &on_volume("E", &["other", "c.mp4"]));
        let jobs = [first.clone(), second.clone(), unknown];

        assert_eq!(warn_if_short_with(&jobs, |_| Some(8 * GIBIBYTE as u64)), None);
        assert_eq!(warn_if_short_with(&jobs, |_| None), None);
        assert_eq!(
            warn_if_short_with(&jobs, |folder| {
                assert_eq!(folder, on_volume("D", &["out"]));
                Some(4 * GIBIBYTE as u64)
            })
            .as_deref(),
            Some("Estimated size for the selected target-rate exports is 5.00 GiB. The destination has 4.00 GiB available. Actual output sizes can vary.")
        );

        let mut elsewhere = second;
        elsewhere.output_path = on_volume("E", &["out", "b.mp4"]);
        assert_eq!(warn_if_short_with(&[first, elsewhere], |_| Some(1)), None, "two destinations: no estimate");
        assert_eq!(warn_if_short_with(&[job("a", &on_volume("D", &["o", "a.mp4"]))], |_| Some(1)), None, "nothing estimated");
    }
}
