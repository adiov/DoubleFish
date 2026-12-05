//! Port of `FFmpegChild` in `src/DoubleFish.Core/Sink/VideoSink.cs`.
//!
//! One ffmpeg child process with its error text collected; standard input is the caller's. The program started is
//! the real ffmpeg where a launcher could be resolved (`FFmpegLocator::resolve`); the process and everything
//! below it sit in a [`ProcessJob`]. A process that ends before its input was closed is noticed at once:
//! whatever it left running is ended, `ended_early` is called, and the next write fails.
//!
//! Where the C# has the `Process.Exited` event and asynchronous reading of the error stream, this has two
//! threads: one that waits for the end of the process, one that reads its error text.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::support::dotnet_text::format_double_custom;
use crate::CancellationToken;

use super::ffmpeg_locator::FFmpegLocator;
use super::process_job::ProcessJob;
use super::threading::lock;
use super::video_sink::{quote, VideoSinkError};

/// Called (on a thread of the child) when the process ends although its input is still open.
pub(crate) type EndedEarly = Box<dyn Fn(VideoSinkError) + Send + Sync>;

struct Shared {
    process: Mutex<Child>,
    job: ProcessJob,
    errors: Mutex<String>,
    errors_complete: AtomicBool,
    output_path: String,
    ended_early: Option<EndedEarly>,
    input_closed: AtomicBool,
    killed: AtomicBool,
    early: Mutex<Option<VideoSinkError>>,
    exit_seen: AtomicBool,
    exit_code: Mutex<Option<i32>>,
}

pub(crate) struct FFmpegChild {
    shared: Arc<Shared>,
    input: Mutex<Option<ChildStdin>>,
    command_line: String,
    program: String,
    process_id: u32,
    disposed: AtomicBool,
}

impl FFmpegChild {
    /// Starts `ffmpeg_path` with `arguments`; the last argument is the output file.
    pub(crate) fn new(ffmpeg_path: &str, arguments: &[String], ended_early: Option<EndedEarly>) -> Result<FFmpegChild, VideoSinkError> {
        let output_path = arguments.last().cloned().unwrap_or_default();
        let program = FFmpegLocator::resolve(ffmpeg_path);
        let command_line = format!("{ffmpeg_path} {}", quote(arguments));
        let mut command = Command::new(&program);
        command.args(arguments).stdin(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }

        #[cfg(unix)]
        {
            // The leader of a process group of its own: what `ProcessJob` ends outside Windows.
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }

        let job = ProcessJob::new();
        let mut process = command
            .spawn()
            .map_err(|error| VideoSinkError::Sink(format!("ffmpeg (\"{ffmpeg_path}\") could not be started: {error}")))?;
        job.add(&process);
        let process_id = process.id();
        let input = process.stdin.take();
        let error_stream = process.stderr.take();
        let shared = Arc::new(Shared {
            process: Mutex::new(process),
            job,
            errors: Mutex::new(String::new()),
            errors_complete: AtomicBool::new(error_stream.is_none()),
            output_path,
            ended_early,
            input_closed: AtomicBool::new(false),
            killed: AtomicBool::new(false),
            early: Mutex::new(None),
            exit_seen: AtomicBool::new(false),
            exit_code: Mutex::new(None),
        });

        if let Some(stream) = error_stream {
            let shared = Arc::clone(&shared);
            let _ = std::thread::Builder::new().name("ffmpeg errors".to_string()).spawn(move || {
                let mut reader = BufReader::new(stream);
                let mut line = Vec::new();
                loop {
                    line.clear();
                    match reader.read_until(b'\n', &mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let text = String::from_utf8_lossy(&line);
                            let mut errors = lock(&shared.errors);
                            if errors.len() < 16384 {
                                errors.push_str(text.trim_end_matches(['\r', '\n']));
                                errors.push('\n');
                            }
                        }
                    }
                }

                shared.errors_complete.store(true, Ordering::SeqCst);
            });
        }

        {
            let shared = Arc::clone(&shared);
            let _ = std::thread::Builder::new().name("ffmpeg exit".to_string()).spawn(move || {
                while shared.poll_exit().is_none() {
                    std::thread::sleep(Duration::from_millis(10));
                }

                shared.on_exited();
            });
        }

        Ok(FFmpegChild { shared, input: Mutex::new(input), command_line, program, process_id, disposed: AtomicBool::new(false) })
    }

    pub(crate) fn command_line(&self) -> &str {
        &self.command_line
    }

    /// The executable that was started (the real ffmpeg behind a launcher, when it could be found).
    pub(crate) fn program(&self) -> &str {
        &self.program
    }

    pub(crate) fn process_id(&self) -> u32 {
        self.process_id
    }

    pub(crate) fn has_exited(&self) -> bool {
        self.shared.poll_exit().is_some()
    }

    pub(crate) fn errors(&self) -> String {
        self.shared.errors()
    }

    /// Writes to the process; a broken pipe or a process that has ended becomes a [`VideoSinkError::Sink`] with what ffmpeg said.
    pub(crate) fn write(&self, bytes: &[u8]) -> Result<(), VideoSinkError> {
        if let Some(early) = lock(&self.shared.early).clone() {
            return Err(early);
        }

        let mut input = lock(&self.input);
        let result = match input.as_mut() {
            Some(pipe) => pipe.write_all(bytes),
            None => Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "the input of ffmpeg was closed")),
        };
        drop(input);
        result.map_err(|error| {
            self.shared.wait_for_exit(Duration::from_millis(2000));
            let said = self.errors();
            VideoSinkError::Sink(format!("ffmpeg stopped reading: {}", if said.is_empty() { error.to_string() } else { said }))
        })
    }

    /// Closes the input, waits for the end and fails when the exit code is not 0. With a token the wait ends with
    /// [`VideoSinkError::Canceled`] when it is cancelled (the process is left to the caller to kill).
    /// With `stall` a process that neither uses processor time nor changes the size of its output
    /// file for that long is killed and reported as a [`VideoSinkError::Sink`].
    pub(crate) fn finish(&self, what: &str, cancellation: Option<&CancellationToken>, stall: Option<Duration>) -> Result<(), VideoSinkError> {
        if let Some(early) = lock(&self.shared.early).clone() {
            return Err(early);
        }

        let cancelled = || cancellation.is_some_and(CancellationToken::is_cancellation_requested);
        self.close_input();
        if cancellation.is_some() || stall.is_some() {
            let mut last = self.shared.activity();
            let mut since = Instant::now();
            let mut sampled = since;
            while !self.shared.wait_for_exit(Duration::from_millis(20)) {
                if cancelled() {
                    return Err(VideoSinkError::Canceled);
                }

                let Some(limit) = stall else {
                    continue;
                };
                if sampled.elapsed().as_secs_f64() * 1000.0 < 250.0 {
                    continue;
                }

                sampled = Instant::now();
                let now = self.shared.activity();
                if now != last {
                    last = now;
                    since = Instant::now();
                } else if since.elapsed() > limit {
                    self.kill();
                    return Err(VideoSinkError::Sink(format!(
                        "ffmpeg ({what}) did not end: its input was closed, and for {} s it used no processor time, read and wrote nothing and its output file did not change (VideoSinkSettings.WriterStallTimeoutSeconds). It was ended.",
                        format_double_custom(limit.as_secs_f64(), 1)
                    )));
                }
            }

            if self.shared.killed.load(Ordering::SeqCst) {
                // Killed from another thread (a cancel): the caller decides what that means; nothing is read from it any more.
                if cancelled() {
                    return Err(VideoSinkError::Canceled);
                }

                return Err(VideoSinkError::Sink(format!("ffmpeg ({what}) was ended before it had finished.")));
            }
        }

        let exit_code = self.shared.wait_for_exit_code();
        self.shared.wait_for_the_errors(Duration::from_millis(1000));
        if exit_code != 0 {
            return Err(VideoSinkError::Sink(format!("ffmpeg ({what}) ended with exit code {exit_code}: {}", self.errors())));
        }

        self.shared.job.release();
        Ok(())
    }

    pub(crate) fn close_input(&self) {
        if self.shared.input_closed.swap(true, Ordering::SeqCst) {
            return;
        }

        if let Some(mut pipe) = lock(&self.input).take() {
            let _ = pipe.flush();
        }
    }

    pub(crate) fn kill(&self) {
        self.shared.kill();
    }

    /// `Dispose()`: ends a process that was not finished. Also runs when the value is dropped.
    pub(crate) fn dispose(&self) {
        if !self.disposed.swap(true, Ordering::SeqCst) {
            self.kill();
        }
    }
}

impl Drop for FFmpegChild {
    fn drop(&mut self) {
        self.dispose();
    }
}

impl Shared {
    fn errors(&self) -> String {
        lock(&self.errors).trim().to_string()
    }

    /// The exit code, when the process has ended.
    fn poll_exit(&self) -> Option<i32> {
        if let Some(code) = *lock(&self.exit_code) {
            return Some(code);
        }

        let mut process = lock(&self.process);
        match process.try_wait() {
            Ok(Some(status)) => {
                #[cfg(unix)]
                let by_signal = std::os::unix::process::ExitStatusExt::signal(&status).map(|signal| 128 + signal);
                #[cfg(not(unix))]
                let by_signal: Option<i32> = None;
                let code = status.code().or(by_signal).unwrap_or(-1);
                *lock(&self.exit_code) = Some(code);
                Some(code)
            }
            _ => None,
        }
    }

    /// `Process.WaitForExit(milliseconds)`.
    fn wait_for_exit(&self, limit: Duration) -> bool {
        let start = Instant::now();
        loop {
            if self.poll_exit().is_some() {
                return true;
            }

            if start.elapsed() >= limit {
                return false;
            }

            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// `Process.WaitForExit()` and `Process.ExitCode`.
    fn wait_for_exit_code(&self) -> i32 {
        loop {
            if let Some(code) = self.poll_exit() {
                return code;
            }

            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The last lines a process wrote can arrive a moment after its end.
    fn wait_for_the_errors(&self, limit: Duration) {
        let start = Instant::now();
        while !self.errors_complete.load(Ordering::SeqCst) && start.elapsed() < limit {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn on_exited(&self) {
        if self.input_closed.load(Ordering::SeqCst) || self.killed.load(Ordering::SeqCst) || self.exit_seen.swap(true, Ordering::SeqCst) {
            return;
        }

        let Some(code) = *lock(&self.exit_code) else {
            return;
        };

        // Whatever a launcher started keeps the pipe and the output file open: end it too, the stream is lost anyway.
        self.job.terminate();
        std::thread::sleep(Duration::from_millis(50)); // the last lines ffmpeg wrote
        let said = self.errors();
        let error = VideoSinkError::Sink(format!(
            "ffmpeg ended before its input was complete (exit code {code}){}",
            if said.is_empty() { ".".to_string() } else { format!(": {said}") }
        ));
        *lock(&self.early) = Some(error.clone());
        if let Some(ended_early) = &self.ended_early {
            ended_early(error);
        }
    }

    /// Signs of life of a process whose input is closed: processor time and bytes read and written, of ffmpeg and
    /// everything below it (the job; where there is none, the processor time of the process alone), and the size of
    /// the output file.
    fn activity(&self) -> (i64, i64, i64) {
        let (cpu, io) = match self.job.activity() {
            Some(job) => job,
            None => (ProcessJob::processor_time_of(&lock(&self.process)), 0),
        };
        let length = std::fs::metadata(&self.output_path).ok().filter(std::fs::Metadata::is_file).map_or(0, |file| file.len() as i64);
        (cpu, io, length)
    }

    fn kill(&self) {
        self.killed.store(true, Ordering::SeqCst);
        let running = self.poll_exit().is_none();
        if running {
            // The whole tree: the process here, what it started through the job.
            let _ = lock(&self.process).kill();
        }

        self.job.terminate(); // also what a launcher that is gone already had started
        if running {
            self.wait_for_exit(Duration::from_millis(5000));
        }

        if running || lock(&self.early).is_some() {
            wait_until_released(&self.output_path, Duration::from_secs(5));
        }
    }
}

/// A killed process can hold the output file for a moment after it is gone (and "ffmpeg" may have been a launcher
/// whose child did the work). Waits until nobody holds the file.
fn wait_until_released(path: &str, limit: Duration) {
    let start = Instant::now();
    while start.elapsed() < limit {
        if !std::path::Path::new(path).is_file() {
            return;
        }

        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0); // FileShare.None
        }

        match options.open(path) {
            Ok(_) => return,
            // UnauthorizedAccessException: not a file that is held, a file that may not be written.
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied && error.raw_os_error() != Some(32) => return,
            Err(_) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}
