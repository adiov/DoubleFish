//! Port of src/DoubleFish.Core/FFmpeg/NvdecMp4Preview.cs.
//!
//! Reads GPU-projected RGB24 frames on the same source frame grid as software playback.
//!
//! **How the C# session maps to this one.** The C# guards `ReadNext` and `Dispose` with a lock,
//! because a playback is disposed while a read may be under way on another thread; here both need
//! the session exclusively (`&mut self`, and the drop), so there is no lock. The C# session owns a
//! token source linked to the caller's token; here the session's own source is cancelled by
//! [`NvdecMp4Preview::stop`] and by a watcher of the caller's token, and the session looks at both.
//! Dropping the session is `Dispose`.

use std::collections::VecDeque;
use std::sync::Arc;

use super::ffmpeg_process::{self, CancellationKillRegistration};
use super::hevc_preview_packets::HevcPreviewPackets;
use super::nvdec_preview_decoder::{DisplayTarget, NvdecPreviewDecoder};
use super::precise_frame_window::PreciseFrameWindow;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::MediaInfo;
use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::remap::Rgb24PreviewSample;
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

#[cfg(test)]
thread_local! {
    /// For the tests of the fallback: a session opened on this thread fails, as the device would,
    /// when it is asked for the source frame of this index.
    pub(crate) static FAIL_AT_FRAME: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
}

/// `new IOException(message)`.
fn io_error(message: &str) -> Error {
    Error::Io(std::io::Error::other(message))
}

/// The pictures between the decoder and the reader: the C# fields `frames`, `nextDisplay`,
/// `nextRead`, `skipNext` and the method `OnDisplay`.
struct DisplayQueue {
    /// A picture in display order; `None` for one that is skipped.
    frames: VecDeque<Option<Vec<u8>>>,
    /// Buffers of `output_bytes` bytes that are free (`ArrayPool<byte>.Shared` in the C#).
    pool: Vec<Vec<u8>>,
    first_frame: i64,
    end_frame: i64,
    output_bytes: usize,
    next_display: i64,
    next_read: i64,
    skip_next: bool,
}

impl DisplayTarget for DisplayQueue {
    /// `OnDisplay(ordinal)`.
    fn get_output_buffer(&mut self, ordinal: i64) -> Result<Option<&mut [u8]>> {
        if ordinal < self.first_frame || ordinal >= self.end_frame {
            return Ok(None);
        }
        if ordinal != self.next_display || self.frames.len() >= 24 {
            return Err(io_error("The decoded HEVC pictures do not follow the source frame grid."));
        }

        let frame = if self.skip_next && ordinal == self.next_read {
            None
        } else {
            Some(self.pool.pop().unwrap_or_else(|| vec![0_u8; self.output_bytes]))
        };
        self.frames.push_back(frame);
        self.next_display += 1;
        Ok(self.frames.back_mut().and_then(|frame| frame.as_deref_mut()))
    }
}

/// What `TryCreate` asks the `R5CMp4RgbConverter` it is given in the C#. A copy of the answers, so
/// that the owner of the converter can build the map (`get_map`) while the session is being made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreviewConverter {
    /// `CanConvertPackedRgb24`.
    pub(crate) can_convert_packed_rgb24: bool,
    /// `IsFullRange`.
    pub(crate) is_full_range: bool,
    /// `UsesBt2020`.
    pub(crate) uses_bt2020: bool,
}

impl From<&R5CMp4RgbConverter> for PreviewConverter {
    fn from(converter: &R5CMp4RgbConverter) -> PreviewConverter {
        PreviewConverter {
            can_convert_packed_rgb24: converter.can_convert_packed_rgb24(),
            is_full_range: converter.is_full_range(),
            uses_bt2020: converter.uses_bt2020(),
        }
    }
}

/// The C# stops at 2048 pixels and decodes wider pictures in software, several times slower. The kernel
/// writes any size, so here the limit is the widest picture the app shows (two eyes of 4096 pixels).
const WIDEST_PREVIEW: i32 = 8192;

/// Reads GPU-projected RGB24 frames on the same source frame grid as software playback.
pub(crate) struct NvdecMp4Preview {
    /// The caller's token.
    cancellation_token: CancellationToken,
    /// `stop`: cancelled by [`Self::stop`] and when the caller's token is cancelled.
    stop: CancellationTokenSource,
    /// The watcher that cancels `stop` with the caller's token (`CreateLinkedTokenSource`).
    link: Option<CancellationKillRegistration>,
    // Dropped in this order: FFmpeg ends first, then the decoder (`Dispose` of the C#).
    packets: Option<HevcPreviewPackets>,
    decoder: NvdecPreviewDecoder<DisplayQueue>,
    end_frame: i64,
    flushed: bool,
    #[cfg(test)]
    fail_at_frame: Option<i64>,
}

impl NvdecMp4Preview {
    /// `TryCreate`: `Ok(None)` when the clip, the picture or the machine does not allow the device
    /// preview. An error is the cancellation or what `get_map` failed with.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_create(
        source: &MediaInfo,
        window: &PreciseFrameWindow,
        width: i32,
        height: i32,
        converter: PreviewConverter,
        view_assist: Option<&R5CMp4ViewAssist>,
        get_map: impl FnOnce() -> Result<Arc<Vec<Rgb24PreviewSample>>>,
        cancellation_token: &CancellationToken,
    ) -> Result<Option<NvdecMp4Preview>> {
        let chroma420 = source.pixel_format == "yuv420p10le";
        let count = source.reported_video_frame_count.filter(|&count| count > 0);
        let Some(count) = count else {
            return Ok(None);
        };
        if width > WIDEST_PREVIEW
            || !converter.can_convert_packed_rgb24
            || !source.has_standard_r5c_mp4_dimensions()
            || source.video_codec != "hevc"
            || !matches!(source.pixel_format.as_str(), "yuv422p10le" | "yuv420p10le")
            || source.bit_depth != 10
            || !source.has_matching_video_frame_rates
            || (chroma420
                && (view_assist.is_some()
                    || source.color_range.as_deref() != Some("tv")
                    || source.color_matrix.as_deref() != Some("bt709")
                    || source.color_transfer.as_deref() != Some("bt709")))
            || source.video_start_time != TimeSpan::ZERO
            || window.first_frame_index >= i64::from(count)
        {
            return Ok(None);
        }

        // `new NvdecMp4Preview(window, count, checked(width * height * 3), cancellationToken)`.
        let output_bytes = width.checked_mul(height).and_then(|size| size.checked_mul(3)).ok_or(Error::Overflow)?;
        let first_frame = window.first_frame_index;
        let end_frame = first_frame.wrapping_add((i64::from(count).wrapping_sub(first_frame)).min(window.frame_count.unwrap_or(i64::MAX)));
        let queue = DisplayQueue {
            frames: VecDeque::new(),
            pool: Vec::new(),
            first_frame,
            end_frame,
            output_bytes: output_bytes.max(0) as usize,
            next_display: first_frame,
            next_read: first_frame,
            skip_next: false,
        };
        let stop = CancellationTokenSource::new();
        let link = {
            let stop = stop.clone();
            ffmpeg_process::register_cancellation_kill(cancellation_token, move || stop.cancel())
        };

        // Leaving early ends the watcher and drops what was made, as the C# `finally` disposes.
        let created = NvdecPreviewDecoder::try_create(
            source.width,
            source.height,
            converter.is_full_range,
            converter.uses_bt2020,
            chroma420,
            view_assist,
            get_map,
            queue,
            &stop.token(),
        )
        .and_then(|decoder| match decoder {
            None => Ok(None),
            Some(decoder) => Ok(Some((decoder, HevcPreviewPackets::open(source, window, &stop.token())?))),
        });
        match created {
            Ok(Some((decoder, packets))) => Ok(Some(NvdecMp4Preview {
                cancellation_token: cancellation_token.clone(),
                stop,
                link: Some(link),
                packets: Some(packets),
                decoder,
                end_frame,
                flushed: false,
                #[cfg(test)]
                fail_at_frame: FAIL_AT_FRAME.with(std::cell::Cell::get),
            })),
            Ok(None) => {
                link.finish();
                Ok(None)
            }
            Err(error) => {
                link.finish();
                if can_fall_back(&error) {
                    Ok(None)
                } else {
                    Err(error)
                }
            }
        }
    }

    /// `stop.Token.ThrowIfCancellationRequested()` of the linked source.
    fn throw_if_stopped(&self) -> Result<()> {
        throw_if_cancellation_requested(&self.cancellation_token)?;
        throw_if_cancellation_requested(&self.stop.token())
    }

    /// `ReadNext(pixels)`: the next picture, or false at the end of the range. An empty buffer
    /// advances one frame without rendering it.
    pub(crate) fn read_next(&mut self, pixels: &mut [u8]) -> Result<bool> {
        self.throw_if_stopped()?;
        if self.decoder.target_mut().next_read == self.end_frame {
            return Ok(false);
        }

        #[cfg(test)]
        if self.fail_at_frame == Some(self.decoder.target_mut().next_read) {
            return Err(io_error("A device failure injected by a test."));
        }

        self.decoder.target_mut().skip_next = pixels.is_empty();
        // A parser submission can announce several reordered pictures at once.
        // The callback puts them in display order before the next packet is read.
        while self.decoder.target_mut().frames.is_empty() && !self.flushed {
            let packets = self.packets.as_mut().ok_or_else(|| Error::invalid_operation("The compressed preview reader is closed."))?;
            match packets.read_next()? {
                Some(ordinal) => self.decoder.submit(packets.payload(), ordinal)?,
                None => {
                    self.flushed = true;
                    self.decoder.flush()?;
                }
            }
        }

        self.throw_if_stopped()?;
        let queue = self.decoder.target_mut();
        let Some(frame) = queue.frames.pop_front() else {
            return Err(io_error("The HEVC preview ended before the requested source frame."));
        };
        if let Some(frame) = frame {
            if !pixels.is_empty() {
                let length = queue.output_bytes.min(pixels.len());
                pixels[..length].copy_from_slice(&frame[..length]);
            }
            queue.pool.push(frame);
        }
        queue.next_read += 1;
        Ok(true)
    }

    /// `Stop()`: ends the session from the side; the next read fails as cancelled.
    pub(crate) fn stop(&self) {
        self.stop.cancel();
    }
}

impl Drop for NvdecMp4Preview {
    fn drop(&mut self) {
        // `packets?.Dispose()` first: FFmpeg ends; then the pictures and the decoder go with the fields.
        drop(self.packets.take());
        if let Some(link) = self.link.take() {
            link.finish();
        }
    }
}

/// `CanFallBack(error)`: true for a failure after which the software session can take over
/// (`IOException`, `InvalidDataException`, `NotSupportedException`, `FFmpegFailedException`,
/// `FFmpegNotFoundException` and the exceptions of a process or library that is not there, which
/// are `FFmpegNotFound` and "not available" in this port).
pub(crate) fn can_fall_back(error: &Error) -> bool {
    matches!(
        error,
        Error::Io(_)
            | Error::EndOfStream(_)
            | Error::FileNotFound { .. }
            | Error::InvalidData(_)
            | Error::NotSupported(_)
            | Error::Api(crate::api::Error::FFmpegFailed { .. } | crate::api::Error::FFmpegNotFound { .. })
    )
}
