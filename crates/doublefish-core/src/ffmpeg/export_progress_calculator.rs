//! Port of src/DoubleFish.Core/FFmpeg/ExportProgressCalculator.cs.

use crate::api::{ExportProgress, ExportStage, MediaInfo, TrimRange};
use crate::support::dotnet_math;
use crate::TimeSpan;

use super::ffmpeg_process::FFmpegProgressSnapshot;

/// Turns FFmpeg's raw progress (frames written, output time) into the [`ExportProgress`] the
/// application shows: a fraction, a frame total and a time estimate.
///
/// The fraction is "output time so far" divided by "length of the trimmed clip". While encoding
/// it stops at [`ExportProgressCalculator::ENCODING_FRACTION_LIMIT`], leaving the last step to
/// the metadata stage and to [`ExportStage::Done`], which alone reports 1.0. The fraction never
/// goes down, even if FFmpeg reports an earlier time (it can, when frames are reordered).
///
/// Not thread safe; the exporter feeds it from one thread at a time.
#[derive(Debug)]
pub(crate) struct ExportProgressCalculator {
    expected_duration: TimeSpan,
    total_frames: i64,
    highest_fraction: f64,
    frames_done: i64,
    latest_fps: f64,
}

/// Below this fraction a time estimate would be a wild guess (the first seconds include start-up
/// work), so none is given.
const SMALLEST_FRACTION_FOR_ETA: f64 = 0.01;

impl ExportProgressCalculator {
    /// Largest fraction reported before the export is done.
    pub(crate) const ENCODING_FRACTION_LIMIT: f64 = 0.99;

    /// Creates a calculator for one export.
    ///
    /// `expected_duration`: length of the part of the clip being converted; zero when unknown.
    /// `frame_rate_fps`: frame rate of the clip in frames per second; zero when unknown.
    /// `exact_frame_count`: known output frame count, if available before encoding.
    pub(crate) fn new(expected_duration: TimeSpan, frame_rate_fps: f64, exact_frame_count: Option<i64>) -> ExportProgressCalculator {
        let mut calculator = ExportProgressCalculator {
            expected_duration: if expected_duration > TimeSpan::ZERO { expected_duration } else { TimeSpan::ZERO },
            total_frames: 0,
            highest_fraction: 0.0,
            frames_done: 0,
            latest_fps: 0.0,
        };
        let has_frame_rate = frame_rate_fps > 0.0 && frame_rate_fps.is_finite();
        if let Some(count) = exact_frame_count.filter(|_| has_frame_rate) {
            calculator.total_frames = count;
            calculator.expected_duration = TimeSpan::from_seconds(count as f64 / frame_rate_fps);
            return calculator;
        }

        calculator.total_frames = if calculator.expected_duration > TimeSpan::ZERO && has_frame_rate {
            (calculator.expected_duration.total_seconds() * frame_rate_fps).round_ties_even() as i64
        } else {
            0
        };
        calculator
    }

    /// Number of frames the export is expected to write; zero when unknown.
    pub(crate) fn total_frames(&self) -> i64 {
        self.total_frames
    }

    /// Number of frames FFmpeg has reported as written so far.
    pub(crate) fn frames_done(&self) -> i64 {
        self.frames_done
    }

    /// The length of the output for a clip and a trim range: the trimmed part of the clip, or,
    /// for a clip of unknown length with both a start and an end set, simply end minus start.
    /// Zero when it cannot be known.
    pub(crate) fn get_expected_duration(source: &MediaInfo, trim: TrimRange) -> TimeSpan {
        if source.duration > TimeSpan::ZERO {
            return trim.get_duration(source.duration);
        }

        let trim_in = trim.r#in.filter(|start| *start > TimeSpan::ZERO).unwrap_or(TimeSpan::ZERO);
        match trim.out {
            Some(trim_out) if trim_out > trim_in => trim_out - trim_in,
            _ => TimeSpan::ZERO,
        }
    }

    /// Converts one FFmpeg progress block into a report for the encoding stage. `elapsed` is the
    /// wall-clock time since the export started.
    pub(crate) fn on_encoding_progress(&mut self, snapshot: &FFmpegProgressSnapshot, elapsed: TimeSpan) -> ExportProgress {
        self.frames_done = self.frames_done.max(snapshot.frame);
        self.latest_fps = snapshot.fps;

        if self.expected_duration > TimeSpan::ZERO {
            let fraction = snapshot.out_time.total_seconds() / self.expected_duration.total_seconds();
            let fraction = dotnet_math::clamp(fraction, 0.0, Self::ENCODING_FRACTION_LIMIT);
            self.highest_fraction = dotnet_math::max(self.highest_fraction, fraction);
        }

        ExportProgress {
            stage: ExportStage::Encoding,
            fraction: self.highest_fraction,
            frames_done: self.frames_done,
            total_frames: self.total_frames,
            fps: self.latest_fps,
            elapsed,
            eta: estimate_remaining(self.highest_fraction, elapsed),
        }
    }

    /// The report for the short stage in which the file is marked as VR180.
    pub(crate) fn on_writing_metadata(&mut self, elapsed: TimeSpan) -> ExportProgress {
        self.highest_fraction = Self::ENCODING_FRACTION_LIMIT;
        ExportProgress {
            stage: ExportStage::WritingMetadata,
            fraction: self.highest_fraction,
            frames_done: self.frames_done,
            total_frames: self.total_frames,
            fps: 0.0,
            elapsed,
            eta: Some(TimeSpan::ZERO),
        }
    }

    /// The final report of a successful export: fraction exactly 1.0.
    pub(crate) fn on_done(&mut self, elapsed: TimeSpan) -> ExportProgress {
        self.highest_fraction = 1.0;
        ExportProgress {
            stage: ExportStage::Done,
            fraction: 1.0,
            frames_done: self.frames_done,
            total_frames: self.total_frames,
            fps: 0.0,
            elapsed,
            eta: Some(TimeSpan::ZERO),
        }
    }
}

/// Remaining time, assuming the rest goes at the average speed so far:
/// elapsed x (1 - fraction) / fraction. `None` while the fraction is too small to extrapolate from.
fn estimate_remaining(fraction: f64, elapsed: TimeSpan) -> Option<TimeSpan> {
    if fraction < SMALLEST_FRACTION_FOR_ETA || elapsed <= TimeSpan::ZERO {
        return None;
    }

    let remaining_seconds = elapsed.total_seconds() * (1.0 - fraction) / fraction;
    Some(TimeSpan::from_seconds(remaining_seconds))
}
