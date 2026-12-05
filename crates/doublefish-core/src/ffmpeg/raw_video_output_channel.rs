//! Port of src/DoubleFish.Core/FFmpeg/RawVideoOutputChannel.cs.

use std::io::Read;

use super::ffmpeg_process::FFmpegChild;
use super::Result;

/// The way raw video frames get from an FFmpeg process into this program.
///
/// **Why not simply FFmpeg's standard output.** FFmpeg hands its output to the operating system
/// in pieces of 32 kB. The pipe that connects a child process's standard output to its parent
/// holds only about 4 kB on Windows, so every one of those pieces has to wait until this program
/// has taken the previous one: two thread switches per 32 kB. Measured with FFmpeg 7.1.1 on
/// 3840 x 2160 frames of 16-bit planes (50 MB each): 233 MB per second, under 5 frames per
/// second, whatever else the machine could do.
///
/// **What is used instead.** On Windows, a named pipe that this program creates with a buffer of
/// [`PIPE_BUFFER_BYTES`]; FFmpeg is told to write its output "file" there. FFmpeg's small pieces
/// then land in the buffer without waiting and are read here in large pieces: 3300 MB per second
/// in the same measurement (the decoder becomes the limit). The pipe has a random name, accepts
/// one connection and refuses connections from other computers. On other systems FFmpeg's
/// standard output is used as it is.
///
/// Difference from the C#: .NET's `PipeOptions.CurrentUserOnly` gives the pipe an access list
/// with the current user alone. Here the pipe has Windows' default access list for the creating
/// user, which lets other accounts read the pipe's attributes but not write into it.
///
/// Use: create the channel, start FFmpeg with [`Self::ffmpeg_target`] as its output, then
/// [`Self::open`]. The frames must be read from the returned stream to its end. Drop the channel
/// after the process has exited.
#[derive(Debug)]
pub(crate) struct RawVideoOutputChannel {
    ffmpeg_target: String,
    #[cfg(windows)]
    named_pipe: Option<windows::ListeningPipe>,
}

/// Size of the named pipe's buffer: 8 MB. From 1 MB upwards the measured throughput no longer
/// depends on it; a 64 kB buffer was five times slower.
pub(crate) const PIPE_BUFFER_BYTES: i32 = 8 * 1024 * 1024;

/// FFmpeg's name for "write to standard output".
const STANDARD_OUTPUT_TARGET: &str = "pipe:1";

/// The stream the frames arrive on.
pub(crate) type RawVideoStream = Box<dyn Read + Send>;

impl RawVideoOutputChannel {
    /// What to put in FFmpeg's command line as the output of the raw frames (after
    /// `-f rawvideo`): a pipe path such as `\\.\pipe\doublefish-3fa9...`, or `pipe:1`.
    pub(crate) fn ffmpeg_target(&self) -> &str {
        &self.ffmpeg_target
    }

    /// Creates a channel and starts listening on it.
    #[cfg(windows)]
    pub(crate) fn create() -> Result<RawVideoOutputChannel> {
        // Listening starts now, before FFmpeg exists, so that its connection attempt can never
        // come too early.
        let pipe = windows::ListeningPipe::create()?;
        Ok(RawVideoOutputChannel { ffmpeg_target: pipe.path().to_string(), named_pipe: Some(pipe) })
    }

    /// Creates a channel.
    #[cfg(not(windows))]
    pub(crate) fn create() -> Result<RawVideoOutputChannel> {
        Ok(RawVideoOutputChannel { ffmpeg_target: STANDARD_OUTPUT_TARGET.to_string() })
    }

    /// Waits until the started FFmpeg process has opened the channel, and returns the stream its
    /// frames arrive on.
    ///
    /// `process` is the FFmpeg process that was started with [`Self::ffmpeg_target`]; its
    /// standard output must not have been taken.
    ///
    /// Returns `None` when the process exited without ever opening the channel (it failed before
    /// producing output, or was killed); its exit code and log say why.
    pub(crate) fn open(&mut self, process: &mut FFmpegChild) -> Option<RawVideoStream> {
        let process_output = process.take_standard_output();

        #[cfg(windows)]
        {
            if let Some(pipe) = self.named_pipe.as_mut() {
                // Nothing is expected on standard output now, but a redirected stream that
                // nobody reads could block the process if it did write.
                if let Some(mut output) = process_output {
                    let _ = std::thread::Builder::new().name("ffmpeg-discard".to_string()).spawn(move || {
                        let _ = std::io::copy(&mut output, &mut std::io::sink());
                    });
                }

                return pipe.wait_for_connection(process);
            }
        }

        process_output.map(|output| Box::new(output) as RawVideoStream)
    }
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io::Read;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{Receiver, RecvTimeoutError};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use super::{RawVideoStream, PIPE_BUFFER_BYTES};
    use crate::ffmpeg::ffmpeg_process::FFmpegChild;
    use crate::ffmpeg::Result;

    type Handle = *mut c_void;

    const PIPE_ACCESS_INBOUND: u32 = 0x0000_0001;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    // Byte stream in both directions of the API, blocking calls.
    const PIPE_TYPE_BYTE_READMODE_BYTE_WAIT: u32 = 0;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const INVALID_HANDLE_VALUE: isize = -1;

    /// How often the wait for FFmpeg's connection looks whether the process is still there.
    const PROCESS_POLL_INTERVAL: Duration = Duration::from_millis(10);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buffer_size: u32,
            in_buffer_size: u32,
            default_time_out: u32,
            security_attributes: *mut c_void,
        ) -> Handle;
        fn ConnectNamedPipe(named_pipe: Handle, overlapped: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    /// A named pipe that waits for its one client.
    #[derive(Debug)]
    pub(super) struct ListeningPipe {
        path: String,
        pipe: File,
        /// Tells whether a client connected; `None` once the answer has been taken.
        connection: Option<Receiver<bool>>,
        connection_thread: Option<JoinHandle<()>>,
    }

    impl ListeningPipe {
        pub(super) fn create() -> Result<ListeningPipe> {
            let path = format!(r"\\.\pipe\doublefish-{}", random_name());
            let wide_path: Vec<u16> = std::ffi::OsStr::new(&path).encode_wide().chain(std::iter::once(0)).collect();
            // SAFETY: the name is NUL-terminated; no security attributes is a valid argument.
            let handle = unsafe {
                CreateNamedPipeW(
                    wide_path.as_ptr(),
                    PIPE_ACCESS_INBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE,
                    PIPE_TYPE_BYTE_READMODE_BYTE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                    1,
                    0,
                    PIPE_BUFFER_BYTES as u32,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if handle as isize == INVALID_HANDLE_VALUE || handle.is_null() {
                return Err(std::io::Error::last_os_error().into());
            }

            // SAFETY: the handle was just created and is owned by the file from here on.
            let pipe = unsafe { File::from_raw_handle(handle) };
            let (sender, receiver) = std::sync::mpsc::channel();
            let handle_number = handle as usize;
            let connection_thread = std::thread::Builder::new().name("ffmpeg-pipe-connect".to_string()).spawn(move || {
                // SAFETY: the handle stays open until this thread has been joined (see `drop`).
                let connected = unsafe {
                    ConnectNamedPipe(handle_number as Handle, std::ptr::null_mut()) != 0 || GetLastError() == ERROR_PIPE_CONNECTED
                };
                let _ = sender.send(connected);
            })?;

            Ok(ListeningPipe { path, pipe, connection: Some(receiver), connection_thread: Some(connection_thread) })
        }

        pub(super) fn path(&self) -> &str {
            &self.path
        }

        pub(super) fn wait_for_connection(&mut self, process: &mut FFmpegChild) -> Option<RawVideoStream> {
            let connection = self.connection.take()?;
            let connected = loop {
                match connection.recv_timeout(PROCESS_POLL_INTERVAL) {
                    Ok(connected) => break connected,
                    Err(RecvTimeoutError::Disconnected) => break false,
                    Err(RecvTimeoutError::Timeout) => {}
                }

                // A process that cannot be asked counts as gone.
                if !matches!(process.try_wait(), Ok(None)) {
                    break match connection.try_recv() {
                        Ok(connected) => connected,
                        // The process exited without opening the pipe: stop waiting for it.
                        Err(_) => {
                            let stopped_by_us = self.connect_to_stop_waiting();
                            connection.recv().unwrap_or(false) && !stopped_by_us
                        }
                    };
                }
            };
            self.join_connection_thread();
            if !connected {
                return None;
            }

            let stream = self.pipe.try_clone().ok()?;
            Some(Box::new(PipeReader { pipe: stream }))
        }

        /// Ends the blocking wait for a client by being that client for a moment. True when
        /// this connection was the one the pipe accepted.
        fn connect_to_stop_waiting(&self) -> bool {
            std::fs::OpenOptions::new().write(true).open(&self.path).is_ok()
        }

        fn join_connection_thread(&mut self) {
            if let Some(thread) = self.connection_thread.take() {
                let _ = thread.join();
            }
        }
    }

    impl Drop for ListeningPipe {
        fn drop(&mut self) {
            if self.connection.take().is_some() {
                // Never opened: the connection thread may still be waiting.
                let _ = self.connect_to_stop_waiting();
            }

            self.join_connection_thread();
            let _ = self.pipe.as_raw_handle();
        }
    }

    /// The reading end of the pipe. The writer closing its end is the end of the stream.
    struct PipeReader {
        pipe: File,
    }

    impl Read for PipeReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            match self.pipe.read(buffer) {
                Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(0),
                other => other,
            }
        }
    }

    /// 32 hexadecimal digits that another program cannot guess (stands in for a GUID).
    fn random_name() -> String {
        use std::hash::{BuildHasher, Hasher};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut name = String::with_capacity(32);
        for _ in 0..2 {
            // `RandomState` is keyed with random numbers from the operating system.
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
            hasher.write_u32(std::process::id());
            name.push_str(&format!("{:016x}", hasher.finish()));
        }

        name
    }
}
