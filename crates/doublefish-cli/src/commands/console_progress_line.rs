//! Port of src/DoubleFish.Cli/Commands/ConsoleProgressLine.cs.

use std::io::Write;
use std::sync::Mutex;

use doublefish_core::api::{ExportProgress, ExportStage};
use doublefish_core::support::dotnet_text;
use doublefish_core::TimeSpan;

use crate::commands::describe;
use crate::console;

/// Shows export progress as one line on standard error, so that standard output stays clean for
/// scripts.
///
/// On a console the line is rewritten in place (carriage return, no line feed). When standard
/// error is redirected to a file or a pipe, rewriting would produce one endless line, so a full
/// line is written instead, at most once per second.
///
/// Reports are written in the order they arrive, under one lock: a late "42%" after "done" would
/// garble the line.
pub struct ConsoleProgressLine {
    rewrite_in_place: bool,
    state: Mutex<State>,
}

struct State {
    writer: Box<dyn Write + Send>,
    last_redirected_report: Option<TimeSpan>,
    last_line_length: usize,
}

impl ConsoleProgressLine {
    /// At most one line per this much export time when standard error is redirected.
    const REDIRECTED_INTERVAL: TimeSpan = TimeSpan::from_ticks(TimeSpan::TICKS_PER_SECOND);

    /// Creates a progress line on standard error.
    pub fn on_standard_error() -> ConsoleProgressLine {
        ConsoleProgressLine::new(Box::new(console::ErrorWriter), !console::is_error_redirected())
    }

    /// Creates a progress line on any writer (used by tests).
    pub fn new(writer: Box<dyn Write + Send>, rewrite_in_place: bool) -> ConsoleProgressLine {
        ConsoleProgressLine {
            rewrite_in_place,
            state: Mutex::new(State { writer, last_redirected_report: None, last_line_length: 0 }),
        }
    }

    /// `IProgress<ExportProgress>.Report`.
    pub fn report(&self, value: &ExportProgress) {
        let line = Self::format(value);
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.rewrite_in_place {
            // Pad with spaces so that a shorter line fully covers the previous one.
            let padded = format!("\r{line:<width$}", width = state.last_line_length);
            let _ = state.writer.write_all(padded.as_bytes());
            state.last_line_length = line.chars().count();
            if value.stage == ExportStage::Done {
                let _ = state.writer.write_all(console::NEW_LINE.as_bytes());
            }
        } else if value.stage != ExportStage::Encoding || state.is_redirected_report_due(value.elapsed) {
            let _ = state.writer.write_all(format!("{line}{}", console::NEW_LINE).as_bytes());
            state.last_redirected_report = Some(value.elapsed);
        }

        let _ = state.writer.flush();
    }

    /// Ends a half-written line, for when the export stops early (failure or Ctrl+C).
    pub fn end_line(&self) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.rewrite_in_place && state.last_line_length > 0 {
            let _ = state.writer.write_all(console::NEW_LINE.as_bytes());
            state.last_line_length = 0;
        }
    }

    /// The text of one progress report, for example
    /// "Encoding  41.7%  frame 25/60  31.5 fps  ETA 0:00:01".
    pub fn format(progress: &ExportProgress) -> String {
        let stage = match progress.stage {
            ExportStage::Encoding => "Encoding",
            ExportStage::WritingMetadata => "Writing metadata",
            ExportStage::Done => "Done",
        };

        let percent = format!("{:>5}%", fixed_one_decimal(progress.fraction * 100.0));
        let frames = if progress.total_frames > 0 {
            format!("frame {}/{}", progress.frames_done, progress.total_frames)
        } else {
            format!("frame {}", progress.frames_done)
        };
        let mut line = format!("{stage} {percent}  {frames}");

        if progress.stage == ExportStage::Encoding {
            line.push_str(&format!("  {} fps", fixed_one_decimal(progress.fps)));
            if let Some(eta) = progress.eta {
                line.push_str(&format!("  ETA {}", describe::time_without_fraction(eta)));
            }
        }

        line
    }
}

impl State {
    fn is_redirected_report_due(&self, elapsed: TimeSpan) -> bool {
        match self.last_redirected_report {
            Some(last) => elapsed - last >= ConsoleProgressLine::REDIRECTED_INTERVAL,
            None => true,
        }
    }
}

/// `value.ToString("0.0", CultureInfo.InvariantCulture)`: the custom format with one decimal that
/// is always written.
fn fixed_one_decimal(value: f64) -> String {
    // "0.#" leaves the decimal out when it is zero; "0.0" writes it.
    let text = dotnet_text::format_double_custom(value, 1);
    if text.contains('.') || !text.bytes().all(|byte| byte.is_ascii_digit() || byte == b'-') {
        text
    } else {
        format!("{text}.0")
    }
}
