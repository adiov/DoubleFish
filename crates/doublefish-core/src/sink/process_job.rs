//! Port of `ProcessJob` in `src/DoubleFish.Core/Sink/VideoSink.cs`.
//!
//! Windows: a job object that ends every process in it when it is closed or terminated: ffmpeg and anything a
//! launcher started for it go down together, also when this process is killed outright.
//!
//! Elsewhere (macOS; not in the C#, which has no job there): the child is started as the leader of a process
//! group of its own (`FFmpegChild` asks for that), and the group is killed when the job is terminated or dropped.
//! A program that is killed outright cannot do that; then ffmpeg ends because its standard input, the pipe from
//! this process, reaches its end. See `README.md`.

use std::process::Child;

/// The process and everything below it, as one thing that can be ended.
pub(crate) struct ProcessJob {
    #[cfg(windows)]
    handle: std::sync::atomic::AtomicIsize,
    #[cfg(not(windows))]
    group: std::sync::atomic::AtomicI32,
}

#[cfg(windows)]
pub(crate) mod native {
    use std::ffi::c_void;

    /// JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION.
    #[repr(C)]
    #[derive(Default)]
    pub(crate) struct JobAccounting {
        pub(crate) total_user_time: i64,
        pub(crate) total_kernel_time: i64,
        pub(crate) this_period_total_user_time: i64,
        pub(crate) this_period_total_kernel_time: i64,
        pub(crate) total_page_fault_count: u32,
        pub(crate) total_processes: u32,
        pub(crate) active_processes: u32,
        pub(crate) total_terminated_processes: u32,
        pub(crate) read_operation_count: u64,
        pub(crate) write_operation_count: u64,
        pub(crate) other_operation_count: u64,
        pub(crate) read_transfer_count: u64,
        pub(crate) write_transfer_count: u64,
        pub(crate) other_transfer_count: u64,
    }

    /// JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
    #[repr(C)]
    #[derive(Default)]
    pub(crate) struct JobObjectExtendedLimitInformation {
        pub(crate) per_process_user_time_limit: i64,
        pub(crate) per_job_user_time_limit: i64,
        pub(crate) limit_flags: u32,
        pub(crate) minimum_working_set_size: usize,
        pub(crate) maximum_working_set_size: usize,
        pub(crate) active_process_limit: u32,
        pub(crate) affinity: usize,
        pub(crate) priority_class: u32,
        pub(crate) scheduling_class: u32,
        pub(crate) read_operation_count: u64,
        pub(crate) write_operation_count: u64,
        pub(crate) other_operation_count: u64,
        pub(crate) read_transfer_count: u64,
        pub(crate) write_transfer_count: u64,
        pub(crate) other_transfer_count: u64,
        pub(crate) process_memory_limit: usize,
        pub(crate) job_memory_limit: usize,
        pub(crate) peak_process_memory_used: usize,
        pub(crate) peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(crate) fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> *mut c_void;
        pub(crate) fn SetInformationJobObject(job: *mut c_void, info_class: i32, info: *const c_void, length: u32) -> i32;
        pub(crate) fn QueryInformationJobObject(job: *mut c_void, info_class: i32, info: *mut c_void, length: u32, returned: *mut u32) -> i32;
        pub(crate) fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        pub(crate) fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
        pub(crate) fn CloseHandle(handle: *mut c_void) -> i32;
        pub(crate) fn GetProcessTimes(process: *mut c_void, creation: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
}

#[cfg(windows)]
impl ProcessJob {
    pub(crate) fn new() -> ProcessJob {
        use std::ffi::c_void;
        use std::sync::atomic::AtomicIsize;

        // SAFETY: no attributes and no name; the result is a handle or null.
        let handle = unsafe { native::CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if handle.is_null() {
            return ProcessJob { handle: AtomicIsize::new(0) };
        }

        let limits = native::JobObjectExtendedLimitInformation { limit_flags: 0x2000, ..Default::default() }; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        let length = std::mem::size_of::<native::JobObjectExtendedLimitInformation>() as u32;
        // SAFETY: a valid job handle and a structure of the size named (class 9 = JobObjectExtendedLimitInformation).
        if unsafe { native::SetInformationJobObject(handle, 9, (&raw const limits).cast::<c_void>(), length) } == 0 {
            // SAFETY: the handle made above, closed once.
            unsafe { native::CloseHandle(handle) };
            return ProcessJob { handle: AtomicIsize::new(0) };
        }

        ProcessJob { handle: AtomicIsize::new(handle as isize) }
    }

    fn handle(&self) -> *mut std::ffi::c_void {
        self.handle.load(std::sync::atomic::Ordering::SeqCst) as *mut std::ffi::c_void
    }

    /// Puts a process (and every process it starts from now on) into the job. False when that was not possible.
    pub(crate) fn add(&self, process: &Child) -> bool {
        use std::os::windows::io::AsRawHandle;

        let handle = self.handle();
        // SAFETY: both handles are valid for the length of the call.
        !handle.is_null() && unsafe { native::AssignProcessToJobObject(handle, process.as_raw_handle().cast()) } != 0
    }

    /// Ends every process in the job now.
    pub(crate) fn terminate(&self) {
        let handle = self.handle();
        if !handle.is_null() {
            // SAFETY: a valid job handle.
            unsafe { native::TerminateJobObject(handle, 1) };
        }
    }

    /// What all processes of the job together have done so far: processor time (100 ns units) and bytes read and
    /// written. `None` when the job could not be made or asked.
    pub(crate) fn activity(&self) -> Option<(i64, i64)> {
        let handle = self.handle();
        if handle.is_null() {
            return None;
        }

        let mut info = native::JobAccounting::default();
        let mut returned = 0_u32;
        let length = std::mem::size_of::<native::JobAccounting>() as u32;
        // SAFETY: a valid job handle and a structure of the size named (class 8 = JobObjectBasicAndIoAccountingInformation).
        if unsafe { native::QueryInformationJobObject(handle, 8, (&raw mut info).cast(), length, &raw mut returned) } == 0 {
            return None;
        }

        Some((info.total_user_time + info.total_kernel_time, info.read_transfer_count.wrapping_add(info.write_transfer_count) as i64))
    }

    /// Nothing is left to end (the process ended by itself with success). Only the process groups need to be told.
    pub(crate) fn release(&self) {}

    /// The processor time of one process (100 ns units), for where there is no job.
    pub(crate) fn processor_time_of(process: &Child) -> i64 {
        use std::os::windows::io::AsRawHandle;

        let (mut creation, mut exit, mut kernel, mut user) = (0_u64, 0_u64, 0_u64, 0_u64);
        // SAFETY: a valid process handle and four FILETIME values (64 bits each).
        if unsafe { native::GetProcessTimes(process.as_raw_handle().cast(), &raw mut creation, &raw mut exit, &raw mut kernel, &raw mut user) } == 0 {
            return 0;
        }

        kernel.wrapping_add(user) as i64
    }
}

#[cfg(windows)]
impl Drop for ProcessJob {
    fn drop(&mut self) {
        let handle = self.handle.swap(0, std::sync::atomic::Ordering::SeqCst);
        if handle != 0 {
            // SAFETY: the handle made in `new`, closed once. Closing the job ends what is still in it.
            unsafe { native::CloseHandle(handle as *mut std::ffi::c_void) };
        }
    }
}

#[cfg(not(windows))]
mod native {
    unsafe extern "C" {
        /// POSIX `kill`; a negative process number names a process group.
        pub(crate) fn kill(process: i32, signal: i32) -> i32;
    }

    pub(crate) const SIGKILL: i32 = 9;
}

#[cfg(not(windows))]
impl ProcessJob {
    pub(crate) fn new() -> ProcessJob {
        ProcessJob { group: std::sync::atomic::AtomicI32::new(0) }
    }

    /// Remembers the process group of a child that was started as the leader of its own group.
    pub(crate) fn add(&self, process: &Child) -> bool {
        match i32::try_from(process.id()) {
            Ok(group) if group > 1 => {
                self.group.store(group, std::sync::atomic::Ordering::SeqCst);
                true
            }
            _ => false,
        }
    }

    /// Ends every process of the group now.
    pub(crate) fn terminate(&self) {
        let group = self.group.load(std::sync::atomic::Ordering::SeqCst);
        if group > 1 {
            // SAFETY: a signal to a process group; a group that is gone is an error code and nothing else.
            unsafe { native::kill(-group, native::SIGKILL) };
        }
    }

    /// There is no accounting for a process group.
    pub(crate) fn activity(&self) -> Option<(i64, i64)> {
        None
    }

    /// The process ended by itself: its group number may be given to another process from now on, so it is forgotten.
    pub(crate) fn release(&self) {
        self.group.store(0, std::sync::atomic::Ordering::SeqCst);
    }

    /// Not measured outside Windows.
    pub(crate) fn processor_time_of(_process: &Child) -> i64 {
        0
    }
}

#[cfg(not(windows))]
impl Drop for ProcessJob {
    fn drop(&mut self) {
        // What a Windows job does when its last handle is closed.
        self.terminate();
    }
}
