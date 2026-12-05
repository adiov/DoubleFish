//! Stand-in for `System.Threading.CancellationToken`, which the C# module takes on every decode call
//! (no C# file of its own: the type comes from the .NET base library).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::crx_types::CrxError;

/// A flag that asks a running decode to stop. Clones share the flag. The default value can never
/// be cancelled (`CancellationToken.None`).
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    flag: Option<Arc<AtomicBool>>,
}

impl CancellationToken {
    /// A token that is never cancelled.
    pub fn none() -> CancellationToken {
        CancellationToken { flag: None }
    }

    /// A token that [`cancel`](Self::cancel) can set (the pair of a `CancellationTokenSource` and its token).
    pub fn cancellable() -> CancellationToken {
        CancellationToken {
            flag: Some(Arc::new(AtomicBool::new(false))),
        }
    }

    /// Requests cancellation; does nothing on a token made by [`none`](Self::none).
    pub fn cancel(&self) {
        if let Some(flag) = &self.flag {
            flag.store(true, Ordering::SeqCst);
        }
    }

    pub fn can_be_canceled(&self) -> bool {
        self.flag.is_some()
    }

    #[inline]
    pub fn is_cancellation_requested(&self) -> bool {
        match &self.flag {
            Some(flag) => flag.load(Ordering::Relaxed),
            None => false,
        }
    }

    /// `ThrowIfCancellationRequested`.
    #[inline]
    pub fn check(&self) -> Result<(), CrxError> {
        if self.is_cancellation_requested() {
            Err(CrxError::Canceled)
        } else {
            Ok(())
        }
    }
}
