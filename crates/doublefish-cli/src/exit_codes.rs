//! Port of src/DoubleFish.Cli/ExitCodes.cs: process exit codes of the command-line converter.

/// The command did what was asked.
pub const SUCCESS: i32 = 0;

/// The command was understood but failed (missing file, FFmpeg error, invalid settings).
pub const FAILED: i32 = 1;

/// The command line itself was wrong (unknown command or option, unreadable value).
pub const USAGE_ERROR: i32 = 2;

/// The user pressed Ctrl+C. 130 is the conventional code for "interrupted" (128 + signal 2).
pub const CANCELLED: i32 = 130;

/// What a .NET process ends with after an exception nobody caught: the C# leaves everything that
/// is not an expected failure "to crash with a stack trace". On Windows that is the exception code
/// 0xE0434352, elsewhere the process aborts (128 + SIGABRT).
pub const UNHANDLED_EXCEPTION: i32 = if cfg!(windows) { 0xE043_4352_u32 as i32 } else { 134 };
