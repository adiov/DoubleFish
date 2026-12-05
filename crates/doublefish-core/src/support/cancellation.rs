//! `System.Threading.CancellationToken` and `CancellationTokenSource`, as far as the engine uses
//! them: a flag that the caller sets and long-running work looks at between steps.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Lets the holder see whether the work it is doing has been cancelled.
///
/// `CancellationToken::none()` (also the `Default`) is `CancellationToken.None`: never cancelled.
/// Each module's error type has its own "cancelled" case for C#'s `OperationCanceledException`.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Option<Arc<AtomicBool>>,
}

impl CancellationToken {
    /// `CancellationToken.None`: a token that is never cancelled.
    pub fn none() -> CancellationToken {
        CancellationToken { cancelled: None }
    }

    /// `CancellationToken.IsCancellationRequested`.
    pub fn is_cancellation_requested(&self) -> bool {
        self.cancelled.as_ref().is_some_and(|flag| flag.load(Ordering::SeqCst))
    }
}

/// The owner's side of a [`CancellationToken`].
#[derive(Clone, Debug, Default)]
pub struct CancellationTokenSource {
    cancelled: Arc<AtomicBool>,
}

impl CancellationTokenSource {
    /// A source that is not cancelled yet.
    pub fn new() -> CancellationTokenSource {
        CancellationTokenSource::default()
    }

    /// `CancellationTokenSource.Token`.
    pub fn token(&self) -> CancellationToken {
        CancellationToken { cancelled: Some(Arc::clone(&self.cancelled)) }
    }

    /// `CancellationTokenSource.Cancel()`.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// `CancellationTokenSource.IsCancellationRequested`.
    pub fn is_cancellation_requested(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}
