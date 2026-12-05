//! Port of src/DoubleFish.Core/FFmpeg/FileAccessRetry.cs.
//!
//! Repeats a file operation that failed because another program was holding the file.
//!
//! **Why.** On Windows a freshly written file is routinely opened for a moment by other programs:
//! the virus scanner, the search indexer, a cloud-sync client. While they hold it, opening it for
//! writing or renaming it fails with "the file is being used by another process" or "access
//! denied". Such a lock goes away by itself within seconds, so the right reaction is to wait
//! briefly and try again, not to give up on a finished encode.

use std::io::ErrorKind;
use std::time::Duration;

use super::{Error, Result};

/// The waits between attempts when finishing an export: six attempts spread over about eight
/// seconds, which outlasts the scanners and sync clients observed (a few seconds at most).
pub(crate) const PATIENT_DELAYS: &[Duration] = &[
    Duration::from_millis(250),
    Duration::from_millis(500),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
];

/// The waits for a check made before work starts, where the user is waiting for an answer: three
/// attempts within about one second.
pub(crate) const BRIEF_DELAYS: &[Duration] = &[Duration::from_millis(250), Duration::from_millis(750)];

/// True for the errors another program's lock produces. Errors that waiting cannot cure (the
/// file or folder does not exist, the path is too long, the file ended early) are not among them.
///
/// In the C#: `UnauthorizedAccessException`, or an `IOException` that is not
/// `FileNotFoundException`, `DirectoryNotFoundException`, `PathTooLongException` or
/// `EndOfStreamException`. Here: a file-system error ([`Error::Io`]) of any other kind.
pub(crate) fn is_sharing_problem(error: &Error) -> bool {
    matches!(error, Error::Io(error) if is_sharing_problem_io(error))
}

/// [`is_sharing_problem`] for a bare file-system error.
pub(crate) fn is_sharing_problem_io(error: &std::io::Error) -> bool {
    // InvalidInput is what Rust reports where .NET throws ArgumentException (a NUL in the path).
    !matches!(error.kind(), ErrorKind::NotFound | ErrorKind::InvalidFilename | ErrorKind::UnexpectedEof | ErrorKind::InvalidInput)
}

/// Runs `file_operation`; when it fails with a sharing problem, waits and runs it again, once
/// per entry of `delays_between_attempts`. The operation must be safe to repeat. The error of
/// the last attempt, and any other kind of error at once, is returned to the caller.
pub(crate) fn run<T>(mut file_operation: impl FnMut() -> Result<T>, delays_between_attempts: &[Duration]) -> Result<T> {
    for delay in delays_between_attempts {
        match file_operation() {
            Ok(value) => return Ok(value),
            Err(error) if is_sharing_problem(&error) => std::thread::sleep(*delay),
            Err(error) => return Err(error),
        }
    }

    // Last attempt: whatever it fails with is the caller's to handle.
    file_operation()
}
