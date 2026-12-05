//! Port of src/DoubleFish.Core/FFmpeg/FFmpegProcess.cs.
//!
//! Runs ffmpeg or ffprobe as a child process. Arguments are passed as a list, one element per
//! argument, so that no manual quoting of paths is needed.
//!
//! Rules shared by all functions:
//!
//! - No console window is shown and standard input is closed, so FFmpeg never waits for a key press.
//! - A non-zero exit code is returned in the result, not as an error; the caller decides how to report it.
//! - When the token is cancelled the whole process tree is killed and [`Error::Cancelled`] is
//!   returned after the process has gone.
//! - The process is tied to the lifetime of this program (see `child_process_lifetime`), so it
//!   cannot keep running after a crash of the host.
//!
//! The C# is asynchronous. Here every function blocks; the error stream is read on a thread of
//! its own, and a watcher thread kills the process when the token is cancelled (the token is a
//! flag that has to be looked at; it cannot call back).
//!
//! A process that is dropped while it still runs is killed with its tree (the C# leaves such a
//! process running until the program ends; no caller relies on that).

use std::io::{BufRead, BufReader, Read};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::support::dotnet_text;
use crate::{CancellationToken, TimeSpan};

use super::bounded_text_tail::BoundedTextTail;
use super::child_process_lifetime::{self, ProcessTie};
use super::ffmpeg_progress_parser::FFmpegProgressParser;
use super::raw_video_output_channel::RawVideoOutputChannel;
use super::{throw_if_cancellation_requested, Error, Result};

/// One progress report parsed from the key=value blocks FFmpeg prints when it is started with
/// `-progress pipe:1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FFmpegProgressSnapshot {
    /// Number of video frames written so far (the `frame` key).
    pub(crate) frame: i64,
    /// Current encoding speed in frames per second (the `fps` key).
    pub(crate) fps: f64,
    /// Timestamp of the last frame written to the output (the `out_time_us` key).
    pub(crate) out_time: TimeSpan,
    /// True for the final block, where FFmpeg prints `progress=end`.
    pub(crate) is_end: bool,
}

/// Outcome of a finished ffmpeg/ffprobe run whose standard output was used for progress or ignored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FFmpegRunResult {
    /// Process exit code; zero means success.
    pub(crate) exit_code: i32,
    /// The last part of the error stream (FFmpeg's log), kept for error messages.
    pub(crate) standard_error: String,
}

/// Outcome of a finished ffmpeg/ffprobe run whose standard output was captured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FFmpegCaptureResult {
    /// Process exit code; zero means success.
    pub(crate) exit_code: i32,
    /// Everything the process wrote to standard output, as raw bytes (a PNG image, ffprobe JSON, ...).
    pub(crate) standard_output: Vec<u8>,
    /// The last part of the error stream (FFmpeg's log), kept for error messages.
    pub(crate) standard_error: String,
}

/// How much of the error stream is kept, in characters. Enough for the last few dozen log lines,
/// which is where FFmpeg states why it failed.
pub(crate) const STANDARD_ERROR_TAIL_MAX_CHARACTERS: i32 = 8 * 1024;

/// How often the watcher thread looks at the cancellation token.
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Receives the progress snapshots of a run. A callback that panics does not hang the run: the
/// rest of the output is still read, and the run then fails with [`Error::InvalidOperation`].
pub(crate) type ProgressCallback<'callback> = &'callback mut dyn FnMut(&FFmpegProgressSnapshot);

/// Runs a long job (an encode) and reports its progress. The caller must include
/// `-progress pipe:1 -nostats` in `arguments`; standard output is then parsed into
/// [`FFmpegProgressSnapshot`] values and is not otherwise available.
///
/// `progress` is called on the calling thread, in the order FFmpeg printed the blocks, and all
/// calls have returned before this function returns.
///
/// Fails with `FFmpegNotFound` when the executable could not be started and with
/// [`Error::Cancelled`] when the token was cancelled (the process tree is killed first).
pub(crate) fn run(
    executable_path: &str,
    arguments: &[String],
    progress: Option<ProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<FFmpegRunResult> {
    throw_if_cancellation_requested(cancellation_token)?;

    let mut process = start(executable_path, arguments, false)?;
    let error_tail_thread = spawn_read_tail(process.take_standard_error());
    let kill_on_cancel = register_process_cancellation_kill(&process, cancellation_token);

    let progress_outcome = match process.take_standard_output() {
        Some(output) => read_progress(output, progress),
        None => Ok(()),
    };
    let exit_code = process.wait();
    let error_tail = join_tail(error_tail_thread);
    finish_cancellation(kill_on_cancel, cancellation_token)?;
    progress_outcome?;

    Ok(FFmpegRunResult { exit_code: exit_code?, standard_error: error_tail })
}

/// Runs a short job and returns everything it wrote to standard output as bytes: ffprobe's JSON,
/// or an image when ffmpeg is told to write to `pipe:1`.
pub(crate) fn run_and_capture_output(
    executable_path: &str,
    arguments: &[String],
    cancellation_token: &CancellationToken,
) -> Result<FFmpegCaptureResult> {
    throw_if_cancellation_requested(cancellation_token)?;

    let mut process = start(executable_path, arguments, false)?;
    let error_tail_thread = spawn_read_tail(process.take_standard_error());
    let kill_on_cancel = register_process_cancellation_kill(&process, cancellation_token);

    let mut output = Vec::new();
    let read_outcome = match process.take_standard_output() {
        Some(mut stream) => stream.read_to_end(&mut output).map(|_| ()),
        None => Ok(()),
    };
    let exit_code = process.wait();
    let error_tail = join_tail(error_tail_thread);
    finish_cancellation(kill_on_cancel, cancellation_token)?;
    read_outcome?;

    Ok(FFmpegCaptureResult { exit_code: exit_code?, standard_output: output, standard_error: error_tail })
}

/// Runs a short job that produces raw video (`-f rawvideo`) and returns the first
/// `expected_bytes` bytes of it, which is one frame when the caller asks for one frame of that
/// size. The frames travel through a [`RawVideoOutputChannel`], which is many times faster than
/// standard output for data of this size.
///
/// `build_arguments` gives the command-line arguments for the output target it is handed
/// ([`RawVideoOutputChannel::ffmpeg_target`]). Anything FFmpeg writes beyond `expected_bytes` is
/// read and dropped.
///
/// Returns the exit code, the bytes received (fewer than expected when FFmpeg wrote less, none
/// when it wrote nothing) and the log tail.
pub(crate) fn run_and_capture_raw_video(
    executable_path: &str,
    build_arguments: impl FnOnce(&str) -> Vec<String>,
    expected_bytes: i32,
    cancellation_token: &CancellationToken,
) -> Result<FFmpegCaptureResult> {
    if expected_bytes < 1 {
        return Err(Error::argument_out_of_range(
            format!("expectedBytes ('{expected_bytes}') must be greater than or equal to '1'."),
            "expectedBytes",
        ));
    }

    throw_if_cancellation_requested(cancellation_token)?;

    let mut channel = RawVideoOutputChannel::create()?;
    let arguments = build_arguments(channel.ffmpeg_target());
    let mut process = start(executable_path, &arguments, false)?;
    let error_tail_thread = spawn_read_tail(process.take_standard_error());

    // Reads on the channel cannot be interrupted; ending the process ends them.
    let kill_on_cancel = register_process_cancellation_kill(&process, cancellation_token);

    let mut data = vec![0_u8; expected_bytes as usize];
    let mut received = 0;
    if let Some(mut stream) = channel.open(&mut process) {
        received = read_up_to_and_drop_the_rest(&mut stream, &mut data);
    }

    let exit_code = process.wait();
    let error_tail = join_tail(error_tail_thread);
    finish_cancellation(kill_on_cancel, cancellation_token)?;

    data.truncate(received);
    Ok(FFmpegCaptureResult { exit_code: exit_code?, standard_output: data, standard_error: error_tail })
}

/// Fills the buffer from the stream as far as the stream goes, then reads on to the end of the
/// stream without keeping anything (so that the writing process is never left waiting). A broken
/// pipe counts as the end. Returns the number of bytes placed in the buffer.
fn read_up_to_and_drop_the_rest(stream: &mut dyn Read, buffer: &mut [u8]) -> usize {
    let mut filled = 0;
    while filled < buffer.len() {
        match stream.read(&mut buffer[filled..]) {
            Ok(0) => return filled,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            // The process ended or was killed; what was received so far is all there is.
            Err(_) => return filled,
        }
    }

    const SCRATCH_BYTES: usize = 64 * 1024;
    let mut scratch = vec![0_u8; SCRATCH_BYTES];
    loop {
        match stream.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }

    filled
}

/// A started ffmpeg or ffprobe process (`System.Diagnostics.Process` in the C#).
///
/// Drain both output streams while the child runs so a full pipe cannot block it.
/// Dropping a running child kills its process tree and waits for it to exit.
#[derive(Debug)]
pub struct FFmpegChild {
    child: Child,
    tree: ProcessTreeKiller,
    exit_code: Option<i32>,
    // Dropped last: the tie may only go once the process has gone.
    _tie: ProcessTie,
}

impl FFmpegChild {
    /// The operating system's number of the process.
    pub(crate) fn id(&self) -> u32 {
        self.child.id()
    }

    /// The stream that feeds the process's standard input; `None` when it was closed at the
    /// start or has been taken before. Drop it to signal the end of the data.
    pub fn take_standard_input(&mut self) -> Option<ChildStdin> {
        self.child.stdin.take()
    }

    /// The process's standard output; `None` when it has been taken before.
    pub fn take_standard_output(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    /// The process's error stream; `None` when it has been taken before.
    pub fn take_standard_error(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    /// Something that can end the process and every process it started, from any thread.
    pub(crate) fn killer(&self) -> ProcessTreeKiller {
        self.tree.clone()
    }

    /// Waits until the process has exited and returns its exit code (`Process.WaitForExit` and
    /// `Process.ExitCode`). May be called again; it then returns the same code.
    pub(crate) fn wait(&mut self) -> Result<i32> {
        if let Some(exit_code) = self.exit_code {
            return Ok(exit_code);
        }

        // Standard input still open here would be closed by `Child::wait`; that is what the
        // callers want (FFmpeg reading `pipe:0` sees the end of its data).
        let status = self.child.wait()?;
        Ok(self.remember(status))
    }

    /// The exit code when the process has exited, `None` while it runs (`Process.HasExited`).
    pub(crate) fn try_wait(&mut self) -> Result<Option<i32>> {
        if let Some(exit_code) = self.exit_code {
            return Ok(Some(exit_code));
        }

        Ok(self.child.try_wait()?.map(|status| self.remember(status)))
    }

    fn remember(&mut self, status: std::process::ExitStatus) -> i32 {
        self.tree.mark_exited();
        let exit_code = exit_code_of(status);
        self.exit_code = Some(exit_code);
        exit_code
    }
}

impl Drop for FFmpegChild {
    fn drop(&mut self) {
        if self.exit_code.is_none() {
            self.tree.kill();
            let _ = self.wait();
        }
    }
}

/// `Process.ExitCode`: on Unix-like systems .NET reports 128 plus the signal number for a
/// process that a signal ended.
fn exit_code_of(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }

    -1
}

/// Starts the process with all three standard streams redirected. The caller owns the returned
/// process: it must read both output streams to their end (a full pipe blocks the child).
///
/// `keep_standard_input_open`: false closes standard input at once, so FFmpeg can never wait for
/// a key press. True leaves it open for a caller that feeds data through it (raw video frames
/// read from `pipe:0`); that caller closes it to signal the end of the data.
///
/// Fails with `FFmpegNotFound` when the executable could not be started.
pub fn start(executable_path: &str, arguments: &[String], keep_standard_input_open: bool) -> Result<FFmpegChild> {
    if dotnet_text::is_null_or_white_space(Some(executable_path)) {
        return Err(Error::argument(
            if executable_path.is_empty() {
                "The value cannot be an empty string."
            } else {
                "The value cannot be an empty string or composed entirely of whitespace."
            },
            "executablePath",
        ));
    }

    // Each argument is its own element; the arguments never pass through a shell. FFmpeg writes
    // file names in its log as UTF-8, and the streams are read as UTF-8.
    let mut command = Command::new(executable_path);
    command.args(arguments).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    os::prepare(&mut command);

    let mut child = command
        .spawn()
        .map_err(|error| Error::ffmpeg_not_found(format!("Could not start '{executable_path}': {error}")))?;

    // If this program dies without cancelling, the system ends the child too.
    let tie = child_process_lifetime::end_with_current_process(&child);
    let tree = ProcessTreeKiller::for_child(&child);

    if !keep_standard_input_open {
        // With nothing to read, FFmpeg cannot stop to ask a question ("Overwrite? [y/N]") or
        // react to stray key presses.
        drop(child.stdin.take());
    }

    Ok(FFmpegChild { child, tree, exit_code: None, _tie: tie })
}

/// Ends a process and every process it started. Safe to use when the process has already exited,
/// from any thread, and more than once (`FFmpegProcess.KillProcessTree` in the C#).
#[derive(Clone, Debug)]
pub(crate) struct ProcessTreeKiller {
    tree: Arc<os::ProcessTree>,
    exited: Arc<AtomicBool>,
}

impl ProcessTreeKiller {
    fn for_child(child: &Child) -> ProcessTreeKiller {
        ProcessTreeKiller { tree: Arc::new(os::ProcessTree::of(child)), exited: Arc::new(AtomicBool::new(false)) }
    }

    /// Ends the process and every process it started.
    pub(crate) fn kill(&self) {
        // After the exit has been collected the process number may belong to another process.
        if !self.exited.load(Ordering::SeqCst) {
            self.tree.kill();
        }
    }

    fn mark_exited(&self) {
        self.exited.store(true, Ordering::SeqCst);
    }
}

/// `FFmpegProcess.KillProcessTree`.
pub(crate) fn kill_process_tree(process: &FFmpegChild) {
    process.tree.kill();
}

#[cfg(windows)]
mod os {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};

    use crate::ffmpeg::child_process_lifetime::windows as native;

    /// `CREATE_NO_WINDOW`: no console window for the child (`ProcessStartInfo.CreateNoWindow`).
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const DUPLICATE_SAME_ACCESS: u32 = 2;

    pub(super) fn prepare(command: &mut Command) {
        command.creation_flags(CREATE_NO_WINDOW);
    }

    /// The child and its descendants: a job of its own (nested in the job that ties the child to
    /// this program), which Windows ends as a whole. .NET walks the process list instead; a job
    /// also catches a descendant whose parent has already gone.
    #[derive(Debug)]
    pub(super) struct ProcessTree {
        job: usize,
        process: usize,
    }

    impl ProcessTree {
        pub(super) fn of(child: &Child) -> ProcessTree {
            let mut process: native::Handle = std::ptr::null_mut();
            // SAFETY: the source handle lives in `child`; the copy is closed in `drop`.
            let duplicated = unsafe {
                native::DuplicateHandle(
                    native::GetCurrentProcess(),
                    child.as_raw_handle(),
                    native::GetCurrentProcess(),
                    &mut process,
                    0,
                    0,
                    DUPLICATE_SAME_ACCESS,
                )
            } != 0;
            if !duplicated {
                process = std::ptr::null_mut();
            }

            let job = native::create_kill_on_close_job().and_then(|job| {
                // SAFETY: both handles are valid.
                if unsafe { native::AssignProcessToJobObject(job, child.as_raw_handle()) } != 0 {
                    Some(job)
                } else {
                    // The process has exited already, or Windows refuses: fall back to the process alone.
                    // SAFETY: the job handle is not used again.
                    unsafe { native::CloseHandle(job) };
                    None
                }
            });

            ProcessTree { job: job.map_or(0, |job| job as usize), process: process as usize }
        }

        pub(super) fn kill(&self) {
            // .NET's Process.Kill ends processes with exit code -1.
            const KILLED_EXIT_CODE: u32 = u32::MAX;
            // SAFETY: the handles stay open until `drop`. Failure means the processes have gone.
            unsafe {
                if self.job != 0 {
                    native::TerminateJobObject(self.job as native::Handle, KILLED_EXIT_CODE);
                }

                if self.process != 0 {
                    native::TerminateProcess(self.process as native::Handle, KILLED_EXIT_CODE);
                }
            }
        }
    }

    impl Drop for ProcessTree {
        fn drop(&mut self) {
            // SAFETY: the handles are owned by this value and not used again. Closing the job
            // ends whatever is still running in it.
            unsafe {
                if self.job != 0 {
                    native::CloseHandle(self.job as native::Handle);
                }

                if self.process != 0 {
                    native::CloseHandle(self.process as native::Handle);
                }
            }
        }
    }
}

#[cfg(unix)]
mod os {
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    const SIGKILL: i32 = 9;

    unsafe extern "C" {
        fn kill(process_id: i32, signal: i32) -> i32;
    }

    pub(super) fn prepare(command: &mut Command) {
        // The child leads a process group of its own, so that it and everything it starts can
        // be ended together (and by the watcher of `child_process_lifetime`).
        command.process_group(0);
    }

    /// The child and its descendants: its process group.
    #[derive(Debug)]
    pub(super) struct ProcessTree {
        process_group_id: i32,
    }

    impl ProcessTree {
        pub(super) fn of(child: &Child) -> ProcessTree {
            ProcessTree { process_group_id: child.id() as i32 }
        }

        pub(super) fn kill(&self) {
            if self.process_group_id > 1 {
                // SAFETY: `kill` has no memory effects; a negative number names a process group.
                // Failure means the group has gone.
                unsafe { kill(-self.process_group_id, SIGKILL) };
            }
        }
    }
}

/// A watcher that runs `kill` on a thread of its own when the token is cancelled. Dropping it
/// ends the watch (`CancellationTokenRegistration` in the C#); a kill that has already begun
/// goes on.
#[derive(Debug)]
pub(crate) struct CancellationKillRegistration {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl CancellationKillRegistration {
    /// Ends the watch and waits for a kill that has begun (`await killTask` in the C#).
    pub(crate) fn finish(mut self) {
        self.stop_watching();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    fn stop_watching(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = &self.thread {
            thread.thread().unpark();
        }
    }
}

impl Drop for CancellationKillRegistration {
    fn drop(&mut self) {
        self.stop_watching();
    }
}

/// Runs `kill` on a dedicated thread when the token is cancelled. The cancelling caller returns
/// at once while the process tree is being terminated, even if other threads are occupied by pipe
/// reads. The owner is responsible for waiting for the exit.
///
/// `kill` ends the process or processes; it must be safe to call late.
pub(crate) fn register_cancellation_kill(
    cancellation_token: &CancellationToken,
    kill: impl FnOnce() + Send + 'static,
) -> CancellationKillRegistration {
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let token = cancellation_token.clone();
    let thread = std::thread::Builder::new()
        .name("ffmpeg-kill-on-cancel".to_string())
        .spawn(move || loop {
            if thread_stop.load(Ordering::SeqCst) {
                return;
            }

            if token.is_cancellation_requested() {
                kill();
                return;
            }

            std::thread::park_timeout(CANCELLATION_POLL_INTERVAL);
        })
        .ok();
    CancellationKillRegistration { stop, thread }
}

fn register_process_cancellation_kill(process: &FFmpegChild, cancellation_token: &CancellationToken) -> CancellationKillRegistration {
    let killer = process.killer();
    register_cancellation_kill(cancellation_token, move || killer.kill())
}

/// After the process has gone: ends the watch, and reports the cancellation when there was one.
fn finish_cancellation(kill_on_cancel: CancellationKillRegistration, cancellation_token: &CancellationToken) -> Result<()> {
    kill_on_cancel.finish();
    throw_if_cancellation_requested(cancellation_token)
}

fn spawn_read_tail(error_stream: Option<ChildStderr>) -> Option<JoinHandle<String>> {
    let error_stream = error_stream?;
    std::thread::Builder::new().name("ffmpeg-log".to_string()).spawn(move || read_tail(error_stream)).ok()
}

fn join_tail(thread: Option<JoinHandle<String>>) -> String {
    thread.and_then(|thread| thread.join().ok()).unwrap_or_default()
}

/// Reads and closes the error stream, keeping only its last part.
pub fn read_tail(error_stream: impl Read) -> String {
    let mut tail = BoundedTextTail::new(STANDARD_ERROR_TAIL_MAX_CHARACTERS).expect("the limit is positive");
    read_text_lines(error_stream, |line| tail.add_line(line));
    tail.to_string()
}

/// Reads and closes the `-progress pipe:1` stream and reports each completed block.
pub(crate) fn read_progress(output_stream: impl Read, mut progress: Option<ProgressCallback<'_>>) -> Result<()> {
    let mut parser = FFmpegProgressParser::new();
    let mut callback_failed = false;
    read_text_lines(output_stream, |line| {
        let Some(snapshot) = parser.add_line(Some(line)) else {
            return;
        };
        let Some(progress) = progress.as_mut() else {
            return;
        };
        if callback_failed {
            return;
        }

        // Keep reading: if the pipe were left unread, FFmpeg would block on its next progress
        // line and never finish.
        if catch_unwind(AssertUnwindSafe(|| progress(&snapshot))).is_err() {
            callback_failed = true;
        }
    });

    if callback_failed {
        return Err(Error::invalid_operation("The progress callback failed."));
    }

    Ok(())
}

/// Reads a text stream to its end and hands over its lines, as `StreamReader.ReadLine` splits
/// them: a line ends at a line feed, a carriage return, or a carriage return followed by a line
/// feed. Bytes that are not UTF-8 become U+FFFD. A read error counts as the end of the stream.
pub(crate) fn read_text_lines(stream: impl Read, mut consume: impl FnMut(&str)) {
    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut line: Vec<u8> = Vec::new();
    let mut has_line = false;
    let mut after_carriage_return = false;
    loop {
        let consumed = {
            let buffer = match reader.fill_buf() {
                Ok(buffer) => buffer,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            };
            if buffer.is_empty() {
                break;
            }

            for &byte in buffer {
                if after_carriage_return {
                    after_carriage_return = false;
                    if byte == b'\n' {
                        continue;
                    }
                }

                match byte {
                    b'\n' | b'\r' => {
                        consume(&String::from_utf8_lossy(&line));
                        line.clear();
                        has_line = false;
                        after_carriage_return = byte == b'\r';
                    }
                    _ => {
                        line.push(byte);
                        has_line = true;
                    }
                }
            }

            buffer.len()
        };
        reader.consume(consumed);
    }

    if has_line {
        consume(&String::from_utf8_lossy(&line));
    }
}
