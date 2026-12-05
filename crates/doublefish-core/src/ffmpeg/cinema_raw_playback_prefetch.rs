//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawPlaybackPrefetch.cs.
//!
//! Reuses one RAW mosaic ahead of the clock-driven preview reader.
//!
//! The C# runs the decode as a task; here it is a thread that owns the spare buffer until the
//! next request joins it. The decode callback takes the decoder crate's token and answers with
//! the decoder crate's error, because that is what it calls and because the worker has to tell a
//! `CrxFormatException` from other failures.

use std::sync::Arc;
use std::thread::JoinHandle;

use doublefish_crx::CrxError;

use crate::CancellationToken;

use super::cinema_raw_decode_ahead::{from_crx_error, LinkedCrxToken};
use super::ffmpeg_process::{self, CancellationKillRegistration};
use super::{throw_if_cancellation_requested, Error, Result};

/// `Action<int, ushort[], CancellationToken>`: decodes a frame into the buffer. Called on the
/// worker thread for a prefetch and on the caller's thread otherwise, never twice at once.
pub(crate) type PrefetchDecode =
    Arc<dyn Fn(i32, &mut [u16], &doublefish_crx::CancellationToken) -> std::result::Result<(), CrxError> + Send + Sync>;

struct Pending {
    index: i32,
    stop: doublefish_crx::CancellationToken,
    /// `CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)`.
    link: CancellationKillRegistration,
    thread: JoinHandle<(Vec<u16>, std::result::Result<bool, CrxError>)>,
}

pub(crate) struct CinemaRawPlaybackPrefetch {
    mosaic_length: usize,
    decode: PrefetchDecode,
    spare: Option<Vec<u16>>,
    pending: Option<Pending>,
}

impl CinemaRawPlaybackPrefetch {
    pub(crate) fn new(mosaic_length: i32, decode: PrefetchDecode) -> CinemaRawPlaybackPrefetch {
        CinemaRawPlaybackPrefetch { mosaic_length: mosaic_length as usize, decode, spare: None, pending: None }
    }

    pub(crate) fn pending_frame(&self) -> Option<i32> {
        self.pending.as_ref().map(|pending| pending.index)
    }

    // Render paths borrow only the current mosaic. The worker owns the decoder and spare
    // until the next request joins it, including when the playback clock skips the guess.
    pub(crate) fn start(&mut self, frame_index: i32, cancellation_token: &CancellationToken) -> Result<()> {
        if self.pending.is_some() {
            return Err(Error::invalid_operation("Wait for the previous RAW prefetch before starting another."));
        }

        let mut destination = self.spare.take().unwrap_or_else(|| vec![0_u16; self.mosaic_length]);
        let stop = doublefish_crx::CancellationToken::cancellable();
        let linked = stop.clone();
        let link = ffmpeg_process::register_cancellation_kill(cancellation_token, move || linked.cancel());
        let token = stop.clone();
        let caller_token = cancellation_token.clone();
        let decode = Arc::clone(&self.decode);
        let thread = std::thread::Builder::new().name("crm-playback-prefetch".to_string()).spawn(move || {
            // token.ThrowIfCancellationRequested()
            if token.is_cancellation_requested() || caller_token.is_cancellation_requested() {
                return (destination, Ok(false));
            }

            let outcome = match decode(frame_index, &mut destination, &token) {
                Ok(()) => Ok(true),
                // If this frame is requested, the ordinary decoder reports any real failure.
                Err(CrxError::Canceled | CrxError::Format(_) | CrxError::Io(_)) => Ok(false),
                Err(error) => Err(error),
            };
            (destination, outcome)
        })?;
        self.pending = Some(Pending { index: frame_index, stop, link, thread });
        Ok(())
    }

    /// Leaves the mosaic of `frame_index` in `current`: the prefetched one when it is this frame
    /// and was decoded (the two buffers then change places), a fresh decode otherwise. (The C#
    /// returns the array that holds the frame.)
    pub(crate) fn take_or_decode(&mut self, frame_index: i32, current: &mut Vec<u16>, cancellation_token: &CancellationToken) -> Result<()> {
        let matches = self.pending_frame() == Some(frame_index);
        let ready = self.finish(!matches, Some(cancellation_token))?;
        throw_if_cancellation_requested(cancellation_token)?;
        if !matches || !ready {
            let linked = LinkedCrxToken::new(cancellation_token);
            return (self.decode)(frame_index, current, linked.token()).map_err(from_crx_error);
        }

        match self.spare.as_mut() {
            Some(spare) => std::mem::swap(current, spare),
            None => return Err(Error::invalid_operation("The RAW prefetch lost its buffer.")),
        }

        Ok(())
    }

    pub(crate) fn discard(&mut self) -> Result<()> {
        self.finish(true, None).map(|_| ())
    }

    fn finish(&mut self, cancel: bool, cancellation_token: Option<&CancellationToken>) -> Result<bool> {
        let Some(pending) = self.pending.take() else {
            return Ok(false);
        };

        if cancel {
            pending.stop.cancel();
        }

        let registration = match cancellation_token {
            Some(token) if !cancel => {
                let worker = pending.stop.clone();
                Some(ffmpeg_process::register_cancellation_kill(token, move || worker.cancel()))
            }
            _ => None,
        };
        let joined = pending.thread.join();
        drop(registration);
        drop(pending.link);
        match joined {
            Ok((buffer, outcome)) => {
                self.spare = Some(buffer);
                outcome.map_err(from_crx_error)
            }
            Err(_) => Err(Error::invalid_operation("The RAW prefetch failed.")),
        }
    }
}

impl Drop for CinemaRawPlaybackPrefetch {
    fn drop(&mut self) {
        let _ = self.discard();
        self.spare = None;
    }
}
