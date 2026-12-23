//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawDecodeAhead.cs.
//!
//! Decodes the mosaics of consecutive RAW frames ahead of the reader, several at a time.
//!
//! [`CinemaRawDecodeAhead::take`] returns frame n and starts a bounded number of following frames
//! on threads of their own (`Task.Run` in the C#), each with its own [`CrxDecoder`] (the file
//! itself is read with positioned reads and is shared). Frames come out in the order they are
//! asked for, whatever order they finish in.
//!
//! At most [`frames_in_flight`] full-resolution mosaics or two reduced mosaics exist at any time.
//! A frame further ahead is started after an earlier one is given up by the next `take`. The
//! buffer a call returns stays valid until the next call.
//!
//! This file also holds the two small bridges between this crate and `doublefish-crx` that the
//! Cinema RAW Light files share: [`from_crx_error`] and [`LinkedCrxToken`].

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use doublefish_crx::{CrmFile, CrxDecoder, CrxError, CrxScale};

use crate::CancellationToken;

use super::ffmpeg_process::{self, CancellationKillRegistration};
use super::{Error, Result};

/// The exceptions of the decoder module as this module's error.
///
/// `CrxFormatException` derives from `Exception` in the C#, not from `InvalidDataException`; this
/// module has no case of its own for it, so it becomes [`Error::InvalidData`]. The two places
/// where the C# tells the two apart (`CinemaRawFullDevelopmentSession.TryOpenAsync` and
/// `CinemaRawPlaybackPrefetch`) look at the [`CrxError`] before it is converted.
pub(crate) fn from_crx_error(error: CrxError) -> Error {
    match error {
        CrxError::Format(message) => Error::InvalidData(message),
        CrxError::NotSupported(message) => Error::NotSupported(message),
        CrxError::Canceled => Error::Cancelled,
        CrxError::Argument(message) => Error::argument(message, ""),
        CrxError::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
        CrxError::Io(error) => Error::Io(error),
    }
}

/// A decoder token that follows a token of this crate: the decoder crate has its own token type,
/// and a token of this crate is a flag that has to be looked at, so a watcher thread carries the
/// cancellation over (the same watcher that kills ffmpeg on cancellation). Dropping the value
/// ends the watch.
pub(crate) struct LinkedCrxToken {
    token: doublefish_crx::CancellationToken,
    _watch: CancellationKillRegistration,
}

impl LinkedCrxToken {
    pub(crate) fn new(cancellation_token: &CancellationToken) -> LinkedCrxToken {
        let token = doublefish_crx::CancellationToken::cancellable();
        if cancellation_token.is_cancellation_requested() {
            token.cancel();
        }

        let linked = token.clone();
        LinkedCrxToken { token, _watch: ffmpeg_process::register_cancellation_kill(cancellation_token, move || linked.cancel()) }
    }

    pub(crate) fn token(&self) -> &doublefish_crx::CancellationToken {
        &self.token
    }
}

/// The frame being used plus the frames decoded ahead of it.
pub(crate) const FRAMES_IN_FLIGHT: i32 = 4;

// Four frames on two threads each occupy eight cores and deliver about 25 frames per second of
// 8192 x 4320 (one frame at a time on four threads: 11), more than the encoder takes at its best preset.
const PLANE_THREADS_PER_FRAME: i32 = 2;

/// The full-size frames that are decoded at once. Not in the C#, which always has four: the encoder in
/// this process at its faster presets takes frames faster than four decoders give them. Two more cost
/// about 370 MB and shorten the wait from 7 to 2 ms per frame; more than six bring nothing. They need
/// twelve threads, so a machine with fewer than sixteen keeps four.
pub(crate) fn frames_in_flight(for_fast_encoder: bool) -> i32 {
    let processors = std::thread::available_parallelism().map_or(1, |count| count.get());
    if for_fast_encoder && processors >= 16 { 6 } else { FRAMES_IN_FLIGHT }
}

/// How long a wait for a frame goes on before the caller's token is looked at again.
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(5);

type DecodedMosaic = std::result::Result<Vec<u16>, CrxError>;

/// One frame that is being decoded or has been decoded (`Task<ushort[]>` in the C#).
struct AheadFrame {
    receiver: Receiver<DecodedMosaic>,
    mosaic: Option<Vec<u16>>,
    thread: Option<JoinHandle<()>>,
}

/// What the decoding threads share with the owner.
struct Shared {
    file: Arc<CrmFile>,
    scale: CrxScale,
    mosaic_length: usize,
    frames_in_flight: i32,
    idle_decoders: Mutex<Vec<CrxDecoder>>,
    /// Buffers that are not in use (`ArrayPool<ushort>.Shared` in the C#).
    spare_mosaics: Mutex<Vec<Vec<u16>>>,
    stop: doublefish_crx::CancellationToken,
}

pub(crate) struct CinemaRawDecodeAhead {
    shared: Arc<Shared>,
    end_frame_exclusive: i64,
    frames: HashMap<i64, AheadFrame>,
}

impl CinemaRawDecodeAhead {
    /// The C# default of `scale` is `CrxScale.Full`.
    /// `frames_in_flight` is for full-size frames; reduced ones are two at a time.
    pub(crate) fn new(
        file: Arc<CrmFile>, mosaic_length: i32, end_frame_exclusive: i64, scale: CrxScale, frames_in_flight: i32,
    ) -> CinemaRawDecodeAhead {
        CinemaRawDecodeAhead {
            shared: Arc::new(Shared {
                file,
                scale,
                mosaic_length: mosaic_length as usize,
                frames_in_flight: if scale == CrxScale::Full { frames_in_flight } else { 2 },
                idle_decoders: Mutex::new(Vec::new()),
                spare_mosaics: Mutex::new(Vec::new()),
                stop: doublefish_crx::CancellationToken::cancellable(),
            }),
            end_frame_exclusive,
            frames: HashMap::new(),
        }
    }

    /// The mosaic of `frame_index`; asking for the same frame again costs nothing.
    ///
    /// # Errors
    /// [`Error::Cancelled`] when the token was cancelled while the frame was being decoded (the
    /// decode itself goes on); the error of the decode otherwise. A failed frame is forgotten,
    /// so that asking for it again decodes it again (the C# keeps the failed task and throws
    /// its exception again).
    pub(crate) fn take(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<&[u16]> {
        let last_wanted = self.end_frame_exclusive.min(frame_index + i64::from(self.shared.frames_in_flight)) - 1;
        let last_started = frame_index.max(last_wanted);
        let others: Vec<i64> = self.frames.keys().copied().filter(|&index| index < frame_index || index > last_started).collect();
        for other in others {
            self.release(other);
        }

        for index in frame_index..=last_started {
            if !self.frames.contains_key(&index) {
                self.frames.insert(index, start_decode(&self.shared, index));
            }
        }

        let frame = self.frames.get_mut(&frame_index).expect("the frame was started above");
        if frame.mosaic.is_none() {
            // Task.WaitAsync: a task that has ended is answered before the token is looked at.
            let mut received = match frame.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Err(worker_failed())),
            };
            while received.is_none() {
                if cancellation_token.is_cancellation_requested() {
                    return Err(Error::Cancelled);
                }

                received = match frame.receiver.recv_timeout(CANCELLATION_POLL_INTERVAL) {
                    Ok(result) => Some(result),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => Some(Err(worker_failed())),
                };
            }

            match received.expect("the loop ends with a result") {
                Ok(mosaic) => frame.mosaic = Some(mosaic),
                Err(error) => {
                    // Its buffer went back when it failed.
                    if let Some(mut failed) = self.frames.remove(&frame_index) {
                        join(&mut failed);
                    }

                    return Err(from_crx_error(error));
                }
            }
        }

        let frame = self.frames.get(&frame_index).expect("the frame is still there");
        Ok(&frame.mosaic.as_ref().expect("the mosaic was stored above")[..self.shared.mosaic_length])
    }

    /// Waits for the frame's decode to end and gives its buffer back. A failed decode of a frame
    /// nobody took is of no interest.
    fn release(&mut self, frame_index: i64) {
        let Some(mut frame) = self.frames.remove(&frame_index) else {
            return;
        };

        let mosaic = frame.mosaic.take().or_else(|| frame.receiver.recv().ok().and_then(DecodedMosaic::ok));
        join(&mut frame);
        if let Some(mosaic) = mosaic {
            return_mosaic(&self.shared, mosaic);
        }
    }
}

impl Drop for CinemaRawDecodeAhead {
    fn drop(&mut self) {
        self.shared.stop.cancel();
        let indices: Vec<i64> = self.frames.keys().copied().collect();
        for index in indices {
            self.release(index);
        }

        self.shared.idle_decoders.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }
}

fn worker_failed() -> CrxError {
    // The decoding thread ended without an answer (it panicked).
    CrxError::Format("The RAW frame could not be decoded ahead.".to_string())
}

fn join(frame: &mut AheadFrame) {
    if let Some(thread) = frame.thread.take() {
        let _ = thread.join();
    }
}

fn return_mosaic(shared: &Shared, mosaic: Vec<u16>) {
    let mut spare = shared.spare_mosaics.lock().unwrap_or_else(PoisonError::into_inner);
    if spare.len() < shared.frames_in_flight as usize {
        spare.push(mosaic);
    }
}

fn start_decode(shared: &Arc<Shared>, frame_index: i64) -> AheadFrame {
    let (sender, receiver) = std::sync::mpsc::channel();
    let worker_shared = Arc::clone(shared);
    let worker_sender = sender.clone();
    let thread = std::thread::Builder::new().name("crm-decode-ahead".to_string()).spawn(move || {
        let _ = worker_sender.send(decode(&worker_shared, frame_index));
    });
    let thread = match thread {
        Ok(thread) => Some(thread),
        Err(error) => {
            let _ = sender.send(Err(CrxError::Io(error)));
            None
        }
    };
    AheadFrame { receiver, mosaic: None, thread }
}

fn decode(shared: &Shared, frame_index: i64) -> DecodedMosaic {
    let idle = shared.idle_decoders.lock().unwrap_or_else(PoisonError::into_inner).pop();
    let mut decoder = match idle {
        Some(decoder) => decoder,
        None => {
            let mut decoder = CrxDecoder::new(&shared.file.video().stream, PLANE_THREADS_PER_FRAME)?;
            decoder.set_reduced_scale_correction(None);
            decoder
        }
    };

    let spare = shared.spare_mosaics.lock().unwrap_or_else(PoisonError::into_inner).pop();
    let mut mosaic = spare.unwrap_or_else(|| vec![0_u16; shared.mosaic_length]);
    if let Err(error) = decoder.decode_bayer_file(&shared.file, frame_index as i32, shared.scale, &mut mosaic, &shared.stop) {
        // A decoder that stopped in the middle of a frame is not used again.
        drop(decoder);
        return_mosaic(shared, mosaic);
        return Err(error);
    }

    shared.idle_decoders.lock().unwrap_or_else(PoisonError::into_inner).push(decoder);
    Ok(mosaic)
}
