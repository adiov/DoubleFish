//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FileAccessRetryTests.cs (it also holds the C#
//! class `ChildProcessLifetimeTests`).
//!
//! The .NET exceptions of the C# tests are the port's errors: `IOException` is
//! `Error::Io` of an unspecific kind, `UnauthorizedAccessException` is `Error::Io` of the kind
//! `PermissionDenied`, `DirectoryNotFoundException` is `Error::Io` of the kind `NotFound`, and
//! `FileNotFoundException`, `EndOfStreamException`, `InvalidDataException` and
//! `NotSupportedException` have their own cases.

/// Retrying file operations that another program's lock made fail.
mod file_access_retry_tests {
    use std::io::ErrorKind;
    use std::time::Duration;

    use crate::ffmpeg::{file_access_retry, Error};

    const TWO_SHORT_WAITS: [Duration; 2] = [Duration::from_millis(5), Duration::from_millis(5)];

    /// `new FileNotFoundException(message)`.
    fn file_not_found(message: &str) -> Error {
        Error::FileNotFound { message: message.to_string(), path: String::new() }
    }

    #[test]
    fn operation_that_succeeds_at_once_runs_once() {
        let mut calls = 0;

        file_access_retry::run(
            || {
                calls += 1;
                Ok(())
            },
            &TWO_SHORT_WAITS,
        )
        .unwrap();

        assert_eq!(1, calls);
    }

    #[test]
    fn sharing_problem_is_retried_until_it_goes_away() {
        let mut calls = 0;

        file_access_retry::run(
            || {
                calls += 1;
                if calls < 3 {
                    return Err(Error::Io(std::io::Error::other("in use")));
                }

                Ok(())
            },
            &TWO_SHORT_WAITS,
        )
        .unwrap();

        assert_eq!(3, calls);
    }

    #[test]
    fn sharing_problem_that_stays_is_thrown_after_one_attempt_per_wait_plus_one() {
        let mut calls = 0;

        let outcome: Result<(), Error> = file_access_retry::run(
            || {
                calls += 1;
                Err(Error::Io(std::io::Error::new(ErrorKind::PermissionDenied, "denied")))
            },
            &TWO_SHORT_WAITS,
        );

        assert!(matches!(&outcome, Err(Error::Io(error)) if error.kind() == ErrorKind::PermissionDenied), "{outcome:?}");
        assert_eq!(3, calls);
    }

    #[test]
    fn errors_that_waiting_cannot_cure_are_thrown_at_once() {
        let mut calls = 0;

        let outcome: Result<(), Error> = file_access_retry::run(
            || {
                calls += 1;
                Err(file_not_found("gone"))
            },
            &TWO_SHORT_WAITS,
        );
        assert!(matches!(outcome, Err(Error::FileNotFound { .. })), "{outcome:?}");
        let outcome: Result<(), Error> = file_access_retry::run(|| Err(Error::invalid_data("not a video")), &TWO_SHORT_WAITS);
        assert!(matches!(outcome, Err(Error::InvalidData(_))), "{outcome:?}");

        assert_eq!(1, calls);
    }

    #[test]
    fn sharing_problems_are_locks_and_denials_not_missing_files() {
        assert!(file_access_retry::is_sharing_problem(&Error::Io(std::io::Error::other("in use"))));
        assert!(file_access_retry::is_sharing_problem(&Error::Io(ErrorKind::PermissionDenied.into())));
        assert!(!file_access_retry::is_sharing_problem(&file_not_found("")));
        // A missing file or folder as the file system reports it.
        assert!(!file_access_retry::is_sharing_problem(&Error::Io(ErrorKind::NotFound.into())));
        assert!(!file_access_retry::is_sharing_problem(&Error::EndOfStream(String::new())));
        assert!(!file_access_retry::is_sharing_problem(&Error::Io(ErrorKind::UnexpectedEof.into())));
        assert!(!file_access_retry::is_sharing_problem(&Error::invalid_data("")));
        assert!(!file_access_retry::is_sharing_problem(&Error::not_supported("")));
    }

    #[test]
    fn patient_delays_outlast_a_lock_of_several_seconds() {
        let total_seconds: f64 = file_access_retry::PATIENT_DELAYS.iter().map(Duration::as_secs_f64).sum();

        assert!((5.0..=15.0).contains(&total_seconds), "{total_seconds}");
    }
}

/// Child processes must not outlive the host (Windows job object).
mod child_process_lifetime_tests {
    #[test]
    fn started_process_joins_the_kill_on_close_job() {
        // `if (!OperatingSystem.IsWindows()) return;`
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use std::process::{Command, Stdio};

            use crate::ffmpeg::child_process_lifetime;

            // Any short-lived console program will do; it is killed at the end.
            let mut process = Command::new(windows_support::system_directory().join("ping.exe"))
                .args(["-n", "30", "127.0.0.1"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .creation_flags(windows_support::CREATE_NO_WINDOW)
                .spawn()
                .expect("ping.exe starts");

            let is_tied = child_process_lifetime::end_with_current_process(&process).is_tied();

            // ping starts no process of its own, so ending it ends its whole tree.
            process.kill().expect("the process can be ended");
            process.wait().expect("the process has ended");
            assert!(is_tied);
        }
    }

    #[test]
    fn process_that_has_already_exited_is_reported_as_not_tied_without_an_error() {
        // `if (!OperatingSystem.IsWindows()) return;`
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use std::process::{Command, Stdio};

            use crate::ffmpeg::child_process_lifetime;

            let mut process = Command::new(windows_support::system_directory().join("cmd.exe"))
                .args(["/c", "exit"])
                .stdin(Stdio::null())
                .creation_flags(windows_support::CREATE_NO_WINDOW)
                .spawn()
                .expect("cmd.exe starts");
            process.wait().expect("the process has ended");

            assert!(!child_process_lifetime::end_with_current_process(&process).is_tied());
        }
    }

    #[cfg(windows)]
    mod windows_support {
        use std::path::PathBuf;

        /// `ProcessStartInfo.CreateNoWindow`.
        pub(super) const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        /// `Environment.SystemDirectory`.
        pub(super) fn system_directory() -> PathBuf {
            PathBuf::from(std::env::var_os("SystemRoot").expect("SystemRoot is set")).join("System32")
        }
    }
}
