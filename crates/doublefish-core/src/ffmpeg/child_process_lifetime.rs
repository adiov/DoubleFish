//! Port of src/DoubleFish.Core/FFmpeg/ChildProcessLifetime.cs.
//!
//! Makes sure no ffmpeg or ffprobe process outlives the program that started it.
//!
//! **Why.** An export is stopped properly when its cancellation token is cancelled. But when the
//! host program dies without getting that far (a crash, "End task" in Task Manager, `kill -9`), a
//! child process started the ordinary way simply carries on: FFmpeg would keep encoding the whole
//! clip at full CPU load and leave its temporary output file behind (reproduced by killing the
//! command-line tool mid-export).
//!
//! **How, on Windows.** Windows offers "job objects" for this. A job is a group of processes;
//! with the option "kill on job close", Windows ends every process in the group when the last
//! handle to the job is closed. This module creates one such job for the lifetime of the host
//! process and never closes its handle, so the handle is closed by Windows exactly when the host
//! process ends, however it ends. Processes started by a member of the job (FFmpeg installed
//! through a package manager is often a small launcher that starts the real ffmpeg.exe) join the
//! job automatically.
//!
//! **How, on macOS** (not in the C#, which does nothing there; not yet run on a Mac). The child
//! is started as the leader of its own process group (`ffmpeg_process::start` does that), and a
//! small `/bin/sh` watcher holds the reading end of a pipe whose writing end only this program
//! has. When this program ends, however it ends, the system closes the writing end; the watcher's
//! `read` then fails and it kills the child's process group. When the child ends first, the
//! watcher is told so through the pipe and leaves without killing anything.
//!
//! **Limits.** On Windows the child is added to the job just after it has started, so a launcher
//! that starts its own child within that instant could let it slip out; the regular cancellation
//! path kills the whole process tree and does not depend on the job. If the system refuses to
//! create the job (or the watcher) or to add a process to it, the process simply runs without
//! this safety net: an export must not fail because of it.

use std::process::Child;

/// What ties one started process to the lifetime of the current process. Keep it for as long as
/// the child runs and drop it after the child has exited.
#[derive(Debug)]
pub(crate) struct ProcessTie {
    is_tied: bool,
    #[cfg(unix)]
    watch: Option<unix::ParentExitWatch>,
}

impl ProcessTie {
    /// True when the safety net is in place; false when it is not available.
    pub(crate) fn is_tied(&self) -> bool {
        self.is_tied
    }
}

/// Ties a started process to the lifetime of the current process. Call it right after the
/// process has started. On systems other than Windows the process must lead its own process group.
#[cfg(windows)]
pub(crate) fn end_with_current_process(process: &Child) -> ProcessTie {
    use std::os::windows::io::AsRawHandle;

    let Some(job) = windows::job_handle() else {
        return ProcessTie { is_tied: false };
    };

    // Fails for a process that has already exited: there is nothing left to tie.
    // SAFETY: both handles are valid: the job is never closed, the process handle lives in `process`.
    let assigned = unsafe { windows::AssignProcessToJobObject(job, process.as_raw_handle()) } != 0;
    ProcessTie { is_tied: assigned }
}

/// Ties a started process to the lifetime of the current process. Call it right after the
/// process has started. The process must lead its own process group.
#[cfg(unix)]
pub(crate) fn end_with_current_process(process: &Child) -> ProcessTie {
    let watch = unix::ParentExitWatch::start(process.id());
    ProcessTie { is_tied: watch.is_some(), watch }
}

#[cfg(not(any(windows, unix)))]
pub(crate) fn end_with_current_process(_process: &Child) -> ProcessTie {
    ProcessTie { is_tied: false }
}

/// The Windows functions and structures involved, declared as documented in the Windows SDK
/// (jobapi2.h, winnt.h). Also used by `ffmpeg_process` for the job that kills one process tree.
#[cfg(windows)]
pub(crate) mod windows {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    pub(crate) type Handle = *mut c_void;

    /// Information class for `SetInformationJobObject` that takes `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    /// Limit flag: end all processes of the job when its last handle is closed.
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(security_attributes: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, information_class: i32, information: *const c_void, information_length_bytes: u32) -> i32;
        pub(crate) fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        pub(crate) fn TerminateJobObject(job: Handle, exit_code: u32) -> i32;
        pub(crate) fn TerminateProcess(process: Handle, exit_code: u32) -> i32;
        pub(crate) fn GetCurrentProcess() -> Handle;
        pub(crate) fn DuplicateHandle(
            source_process: Handle,
            source: Handle,
            target_process: Handle,
            target: *mut Handle,
            desired_access: u32,
            inherit_handle: i32,
            options: u32,
        ) -> i32;
        pub(crate) fn CloseHandle(handle: Handle) -> i32;
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    /// A new job whose processes all end when its last handle is closed, or `None` when Windows
    /// refuses. The caller owns the handle.
    pub(crate) fn create_kill_on_close_job() -> Option<Handle> {
        // SAFETY: no security attributes and no name are valid arguments.
        let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if job.is_null() {
            return None;
        }

        let mut limits = JobObjectExtendedLimitInformation::default();
        limits.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the structure has the layout and size the information class asks for.
        let configured = unsafe {
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                std::ptr::from_ref(&limits).cast(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        } != 0;
        if !configured {
            // A job without the kill-on-close option would be of no use.
            // SAFETY: the handle was just created and is not used again.
            unsafe { CloseHandle(job) };
            return None;
        }

        Some(job)
    }

    /// The job for the lifetime of the host process, created on first use. `None` when the job
    /// could not be created. Deliberately never closed: closing it is what kills the children.
    pub(crate) fn job_handle() -> Option<Handle> {
        static JOB_HANDLE: OnceLock<usize> = OnceLock::new();
        let job = *JOB_HANDLE.get_or_init(|| create_kill_on_close_job().map_or(0, |job| job as usize));
        (job != 0).then_some(job as Handle)
    }
}

#[cfg(unix)]
mod unix {
    use std::io::Write;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, ChildStdin, Command, Stdio};

    /// The `/bin/sh` process that kills a process group when this program is gone.
    #[derive(Debug)]
    pub(super) struct ParentExitWatch {
        watcher: Child,
        still_alive: Option<ChildStdin>,
    }

    impl ParentExitWatch {
        /// Starts the watcher for the process group led by `process_group_id`.
        pub(super) fn start(process_group_id: u32) -> Option<ParentExitWatch> {
            // `read` succeeds when a whole line arrives (the child has ended: leave) and fails
            // when the pipe closes without one (this program is gone: kill the group).
            let mut watcher = Command::new("/bin/sh")
                .arg("-c")
                .arg(r#"read -r line || kill -KILL -- "-$0" 2>/dev/null"#)
                .arg(process_group_id.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                // Its own group, so that a signal sent to this program's group does not end it first.
                .process_group(0)
                .spawn()
                .ok()?;
            let still_alive = watcher.stdin.take();
            Some(ParentExitWatch { watcher, still_alive })
        }
    }

    impl Drop for ParentExitWatch {
        fn drop(&mut self) {
            if let Some(mut pipe) = self.still_alive.take() {
                // A failed write leaves the watcher to its kill, which then finds no such group.
                let _ = pipe.write_all(b"done\n");
            }

            let _ = self.watcher.wait();
        }
    }
}
