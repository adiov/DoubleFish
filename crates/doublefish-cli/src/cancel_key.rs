//! `Console.CancelKeyPress` of src/DoubleFish.Cli/Program.cs: Ctrl+C (and Ctrl+Break) cancel the
//! running command instead of ending the process, so that the engine can stop FFmpeg and delete
//! the incomplete output file.
//!
//! A hand-written handler, no crate: `SetConsoleCtrlHandler` on Windows, `signal` for SIGINT and
//! SIGQUIT (the two signals .NET reports as `CancelKeyPress`) elsewhere. The handler only sets the
//! flag of the [`CancellationTokenSource`], which is all that may be done in a signal handler.

use std::sync::OnceLock;

use doublefish_core::{CancellationToken, CancellationTokenSource};

/// The source the handler cancels. Set once, before the handler is installed.
static CANCELLATION: OnceLock<CancellationTokenSource> = OnceLock::new();

/// Installs the handler (once per process) and returns the token it cancels.
pub fn install() -> CancellationToken {
    let mut first_call = false;
    let source = CANCELLATION.get_or_init(|| {
        first_call = true;
        CancellationTokenSource::new()
    });
    if first_call {
        platform::install();
    }

    source.token()
}

/// What the handler does: `eventArgs.Cancel = true; cancellation.Cancel();`.
fn cancel() {
    // `OnceLock::get` on an initialized cell is one atomic load, and `cancel` is one atomic store.
    if let Some(source) = CANCELLATION.get() {
        source.cancel();
    }
}

#[cfg(windows)]
mod platform {
    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }

    /// Runs on a thread the system starts for the event. Returning nonzero says "handled": the
    /// process stays alive (`eventArgs.Cancel = true`). Closing the console window, logging off
    /// and shutting down are left to the default handler, which ends the process, as in .NET.
    unsafe extern "system" fn handler(control_type: u32) -> i32 {
        if control_type == CTRL_C_EVENT || control_type == CTRL_BREAK_EVENT {
            super::cancel();
            1
        } else {
            0
        }
    }

    pub(super) fn install() {
        // SAFETY: `handler` is a function with the signature the system calls and lives as long
        // as the process. A failure leaves the default behaviour (Ctrl+C ends the process).
        unsafe {
            SetConsoleCtrlHandler(Some(handler), 1);
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use std::ffi::c_int;

    const SIGINT: c_int = 2;
    const SIGQUIT: c_int = 3;

    unsafe extern "C" {
        fn signal(signal_number: c_int, handler: extern "C" fn(c_int)) -> usize;
    }

    /// Runs as a signal handler: only async-signal-safe work (two atomic operations).
    extern "C" fn handler(_signal_number: c_int) {
        super::cancel();
    }

    pub(super) fn install() {
        // SAFETY: `handler` has the signature of a signal handler, lives as long as the process
        // and does nothing a signal handler may not do. A failure leaves the default behaviour.
        unsafe {
            signal(SIGINT, handler);
            signal(SIGQUIT, handler);
        }
    }
}
