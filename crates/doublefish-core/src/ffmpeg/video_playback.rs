//! Port of src/DoubleFish.Core/FFmpeg/VideoPlayback.cs.
//!
//! The C# class is in the namespace `DoubleFish.Core.Api`.
//!
//! **How the C# session maps to this one.** The C# is asynchronous: `OpenAsync` returns a task,
//! `ReadNextFrameAsync` returns a task per frame, and `DisposeAsync` ends the session. Here
//! [`VideoPlayback::open`] and [`VideoPlayback::read_next_frame`] block the calling thread, so a
//! program with a user interface calls them from a worker thread and cancels through the token
//! given at the opening (which ends FFmpeg and with it a read that is waiting). Dropping the
//! session is `DisposeAsync`: FFmpeg is killed, and the drop returns once the process has gone.
//!
//! **Threads.** One thread per session owns the FFmpeg process and its video pipe. The session
//! hands it a buffer to fill and gets the buffer back with the number of bytes read (the C#'s
//! `ReadDecodedFrameAsync` task); with read-ahead the next frame is being read while the current
//! one is converted, as in the C#. A second thread reads FFmpeg's log, and a third watches the
//! cancellation token.
//!
//! **The device preview.** A supported R5 C HEVC clip is decoded and projected on an NVIDIA card
//! (`NvdecMp4Preview`, Windows only), as in the C#; such a session has no FFmpeg decoding process
//! and no reading thread. When the device fails on the way, the session goes on in a software
//! session opened at the frame the device stopped at. On a machine or a system without NVDEC every
//! session decodes by FFmpeg.

use std::io::Read;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use super::cinema_raw_frame_source;
use super::ffmpeg_errors;
use super::ffmpeg_installation;
use super::ffmpeg_process::{self, CancellationKillRegistration, FFmpegChild, ProcessTreeKiller};
use super::nvdec_mp4_preview::{self, NvdecMp4Preview, PreviewConverter};
use super::precise_decode_command;
use super::precise_decode_size;
use super::precise_frame_format::PreciseFrameFormat;
use super::precise_frame_window::PreciseFrameWindow;
use super::precise_preview::{self, Mp4Projection};
use super::precise_stabilized_remap::PreciseStabilizedRemap;
use super::preview_command_builder;
use super::r5c_mp4_source_preview::{self, R5CMp4SourcePreview};
use super::raw_video_output_channel::RawVideoOutputChannel;
use super::theater_preview::{self, TheaterPreview};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{
    ColorTransform, ConversionSettings, FactoryLensModel, MediaInfo, ProjectionMode, Rotation, TheaterCrop,
    TrimRange, VideoOutputLayout,
};
use crate::color::{eye_match::EyeMatch, lut_provider};
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::pixel_format_family;
use crate::remap::{precise_remap_requests, FrameResampler, NativeFisheyePreview, RemapEyeRequest, RemapPlanCache, TheaterGeometry};
use crate::{CancellationToken, TimeSpan};

/// `Action<ReadOnlyMemory<byte>, Memory<byte>, long>`: turns one decoded frame into the RGB24
/// rows of the preview; the number is the frame's index on the source's frame-rate grid.
type ConvertFrame = Box<dyn FnMut(&[u8], &mut [u8], i64) -> Result<()> + Send>;

#[derive(Clone, Copy)]
enum PlaybackView {
    Desktop,
    NativeFisheye,
    Headset,
}

/// What happens to a decoded frame on its way to the caller's buffer (the C# fields
/// `convertFrame`, `resampler` and `stabilization`, of which at most one road is taken).
enum FrameRoad {
    /// The decoded frame is the RGB24 picture.
    Copy,
    /// `convertFrame`.
    Convert(ConvertFrame),
    /// `resampler` without `stabilization`: remap, then 16 to 8 bits.
    Resample(FrameResampler),
    /// `stabilization`: the remap of each frame with its own rotation, then 16 to 8 bits.
    Stabilize(Box<PreciseStabilizedRemap<'static>>),
}

/// One answer of the reading thread: the buffer it was given, how many bytes of it were filled,
/// and, when the stream ended inside it, how the process ended.
struct DecodedRead {
    buffer: Vec<u8>,
    count: usize,
    /// FFmpeg's exit code and the tail of its log, once the stream has ended.
    exit: Option<(Result<i32>, String)>,
}

/// `Func<long, VideoPlayback> openFallback`: opens the software session at a frame.
type OpenFallback = Box<dyn FnOnce(i64) -> Result<VideoPlayback> + Send>;

/// The device road of a session (the C# fields `devicePreview`, `openFallback` and `softwareFallback`).
struct DeviceSession {
    /// `devicePreview`; `None` once it has failed and was disposed.
    preview: Option<NvdecMp4Preview>,
    open_fallback: Option<OpenFallback>,
    /// The software session that took over after a failure of the device.
    software_fallback: Option<Box<VideoPlayback>>,
}

/// Streams consecutive RGB24 preview frames from one FFmpeg session. Read frames sequentially
/// and drop the session before seeking or changing the preview settings.
pub struct VideoPlayback {
    width: i32,
    height: i32,
    /// Applied once at the public frame boundary, including after a device fallback.
    eye_match: Option<EyeMatch>,
    first_frame_index: i64,
    cancellation_token: CancellationToken,
    frame_count: Option<i64>,
    road: FrameRoad,
    remapped: Vec<u8>,
    /// The buffer of the next read; `None` while the reading thread has it.
    decoded: Option<Vec<u8>>,
    read_ahead_buffer: Option<Vec<u8>>,
    /// `pendingRead`: true while a read that was started ahead has not been collected.
    pending_read: bool,
    next_frame_index: i64,
    ended: bool,

    /// `None` for a session that decodes by FFmpeg.
    device: Option<DeviceSession>,
    // The FFmpeg process and its reading thread; none of them in a device session.
    killer: Option<ProcessTreeKiller>,
    cancel_process: Option<CancellationKillRegistration>,
    requests: Option<Sender<Vec<u8>>>,
    results: Option<Receiver<DecodedRead>>,
    reader: Option<JoinHandle<()>>,
}

/// A session may be opened on one thread and read or dropped on another.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VideoPlayback>();
};

impl std::fmt::Debug for VideoPlayback {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VideoPlayback")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("first_frame_index", &self.first_frame_index)
            .field("next_frame_index", &self.next_frame_index)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

impl VideoPlayback {
    /// The C# constructor of a session that decodes by FFmpeg. `build_arguments` gives the
    /// command line for the output target it is handed. (`read_ahead` defaults to false in the C#.)
    #[allow(clippy::too_many_arguments)]
    fn new(
        width: i32,
        height: i32,
        window: &PreciseFrameWindow,
        decoded_bytes: usize,
        road: FrameRoad,
        remapped_bytes: usize,
        build_arguments: impl FnOnce(&str) -> Result<Vec<String>>,
        cancellation_token: &CancellationToken,
        read_ahead: bool,
    ) -> Result<VideoPlayback> {
        let frame_count = window.frame_count;
        let decoded = vec![0_u8; decoded_bytes];
        let read_ahead_buffer = (read_ahead && frame_count != Some(1)).then(|| vec![0_u8; decoded_bytes]);
        let remapped = vec![0_u8; remapped_bytes];

        let tools = ffmpeg_installation::locate()?;
        let mut channel = RawVideoOutputChannel::create()?;
        // A failure here drops the channel, as the C# `catch` does.
        let mut process = ffmpeg_process::start(&tools.ffmpeg_path, &build_arguments(channel.ffmpeg_target())?, false)?;

        let killer = process.killer();
        let cancel_process = {
            let killer = killer.clone();
            ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill())
        };
        let error = process
            .take_standard_error()
            .and_then(|stream| std::thread::Builder::new().name("ffmpeg-log".to_string()).spawn(move || ffmpeg_process::read_tail(stream)).ok());

        let (requests, requested) = std::sync::mpsc::channel::<Vec<u8>>();
        let (answers, results) = std::sync::mpsc::channel::<DecodedRead>();
        let reader = std::thread::Builder::new()
            .name("ffmpeg-playback".to_string())
            .spawn(move || read_decoded_frames(&mut channel, process, error, &requested, &answers));
        let reader = match reader {
            Ok(reader) => reader,
            Err(error) => {
                // The closure, and with it the process, has been dropped: FFmpeg is gone.
                cancel_process.finish();
                return Err(error.into());
            }
        };

        Ok(VideoPlayback {
            width,
            height,
            eye_match: None,
            first_frame_index: window.first_frame_index,
            cancellation_token: cancellation_token.clone(),
            frame_count,
            road,
            remapped,
            decoded: Some(decoded),
            read_ahead_buffer,
            pending_read: false,
            next_frame_index: window.first_frame_index,
            ended: false,
            device: None,
            killer: Some(killer),
            cancel_process: Some(cancel_process),
            requests: Some(requests),
            results: Some(results),
            reader: Some(reader),
        })
    }

    /// The C# constructor of a session around a device preview.
    fn new_device(
        width: i32,
        height: i32,
        window: &PreciseFrameWindow,
        device_preview: NvdecMp4Preview,
        open_fallback: OpenFallback,
        cancellation_token: &CancellationToken,
    ) -> VideoPlayback {
        VideoPlayback {
            width,
            height,
            eye_match: None,
            first_frame_index: window.first_frame_index,
            cancellation_token: cancellation_token.clone(),
            frame_count: None,
            road: FrameRoad::Copy,
            remapped: Vec::new(),
            decoded: None,
            read_ahead_buffer: None,
            pending_read: false,
            next_frame_index: window.first_frame_index,
            ended: false,
            device: Some(DeviceSession { preview: Some(device_preview), open_fallback: Some(open_fallback), software_fallback: None }),
            killer: None,
            cancel_process: None,
            requests: None,
            results: None,
            reader: None,
        }
    }

    /// Width of the RGB24 preview in pixels.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Height of the RGB24 preview in pixels.
    pub fn height(&self) -> i32 {
        self.height
    }

    /// Index of the first frame on the source's average frame-rate grid.
    pub fn first_frame_index(&self) -> i64 {
        self.first_frame_index
    }

    /// `IsUsingDevicePreview`: whether the frames are decoded on the graphics card.
    pub(crate) fn is_using_device_preview(&self) -> bool {
        self.device.as_ref().is_some_and(|device| device.software_fallback.is_none())
    }

    /// Opens a playback range. Pass no settings to show the original fisheye image. The
    /// cancellation token applies to the whole session.
    pub fn open(
        source: &MediaInfo,
        settings: Option<&ConversionSettings>,
        range: &TrimRange,
        max_width_pixels: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<VideoPlayback> {
        open(source, settings, range, max_width_pixels, None, cancellation_token, None, None, PlaybackView::Desktop)
    }

    /// Projects the moving headset preview. Fast projection uses bilinear sampling to
    /// keep up with playback while preserving all of the clip's geometry and color edits.
    pub fn open_headset(
        source: &MediaInfo,
        settings: &ConversionSettings,
        range: &TrimRange,
        max_width_pixels: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<VideoPlayback> {
        open(source, Some(settings), range, max_width_pixels, None, cancellation_token, None, None, PlaybackView::Headset)
    }

    /// Opens a playback range of the unconverted source, with the calibrated colour of an R5 C
    /// clip when a lens model (and a colour) are given, and as the two physical fisheye halves
    /// when `native_fisheye` is set. (`color` defaults to null and `native_fisheye` to false in
    /// the C#, where this member is internal; the desktop application calls it.)
    pub fn open_source(
        source: &MediaInfo,
        lens_model: Option<&FactoryLensModel>,
        range: &TrimRange,
        max_width_pixels: i32,
        cancellation_token: &CancellationToken,
        color: Option<&ColorTransform>,
        native_fisheye: bool,
    ) -> Result<VideoPlayback> {
        let view = if native_fisheye { PlaybackView::NativeFisheye } else { PlaybackView::Desktop };
        open(source, None, range, max_width_pixels, None, cancellation_token, lens_model, color, view)
    }

    /// Opens a playback range projected with the selected Theater crop.
    pub fn open_theater(
        source: &MediaInfo,
        settings: &ConversionSettings,
        range: &TrimRange,
        max_width_pixels: i32,
        layout: VideoOutputLayout,
        crop: TheaterCrop,
        cancellation_token: &CancellationToken,
    ) -> Result<VideoPlayback> {
        open(
            source,
            Some(settings),
            range,
            max_width_pixels,
            Some(TheaterPreview::new(layout, crop)),
            cancellation_token,
            None,
            None,
            PlaybackView::Desktop,
        )
    }

    /// Writes the next tightly packed RGB24 frame, or returns false at end of stream. An empty
    /// buffer advances one frame without rendering it.
    ///
    /// Blocks until the frame is there. Fails with [`Error::Cancelled`] once the session's token
    /// is cancelled, and with `FFmpegFailed` when FFmpeg could not play the range.
    pub fn read_next_frame(&mut self, pixels: &mut [u8]) -> Result<bool> {
        let frame_bytes = self.width.checked_mul(self.height).and_then(|size| size.checked_mul(3)).ok_or(Error::Overflow)?;
        if !pixels.is_empty() && pixels.len() as i64 != i64::from(frame_bytes) {
            return Err(Error::argument("The buffer must hold one RGB24 preview frame.", "pixels"));
        }

        // `Task.Run(..., cancellationToken)` does not start its work under a cancelled token.
        throw_if_cancellation_requested(&self.cancellation_token)?;
        let ready = self.read_next_frame_core(pixels)?;
        if ready && !pixels.is_empty() {
            if let Some(correction) = self.eye_match {
                correction.apply_stereo_rgb24(pixels, self.width as usize);
            }
        }
        Ok(ready)
    }

    fn read_next_frame_core(&mut self, pixels: &mut [u8]) -> Result<bool> {
        if self.ended {
            return Ok(false);
        }

        if self.device.is_some() {
            return self.read_next_device_frame(pixels);
        }

        if !self.pending_read {
            let buffer = self.decoded.take().unwrap_or_default();
            self.start_read(buffer);
        }

        let read = self.results.as_ref().and_then(|results| results.recv().ok());
        self.pending_read = false;
        let Some(read) = read else {
            // The reading thread has gone without an answer; it never does unless it panicked.
            self.ended = true;
            throw_if_cancellation_requested(&self.cancellation_token)?;
            return Err(Error::invalid_operation("The playback reader stopped unexpectedly."));
        };
        let frame_length = read.buffer.len();
        self.decoded = Some(read.buffer);
        throw_if_cancellation_requested(&self.cancellation_token)?;
        if read.count < frame_length {
            self.ended = true;
            let (exit_code, message) = read.exit.unwrap_or_else(|| (Ok(0), String::new()));
            throw_if_cancellation_requested(&self.cancellation_token)?;
            let exit_code = exit_code?;
            if exit_code != 0 {
                return Err(ffmpeg_errors::create("FFmpeg could not play the preview", exit_code, &message));
            }
            if read.count != 0 {
                return Err(ffmpeg_errors::failed("FFmpeg returned an incomplete playback frame.", 0, message));
            }
            return Ok(false);
        }

        let more_frames_follow =
            self.frame_count.is_none_or(|limit| self.next_frame_index.wrapping_sub(self.first_frame_index).wrapping_add(1) < limit);
        let frame_is_in_read_ahead_buffer = self.read_ahead_buffer.is_some() && more_frames_follow;
        if frame_is_in_read_ahead_buffer {
            // Keep the current raster available to the converter while FFmpeg fills the other buffer.
            let other = self.read_ahead_buffer.take().unwrap_or_default();
            self.read_ahead_buffer = self.decoded.take();
            self.start_read(other);
            self.pending_read = true;
        }

        if !pixels.is_empty() {
            let frame = if frame_is_in_read_ahead_buffer { self.read_ahead_buffer.as_deref() } else { self.decoded.as_deref() };
            let frame = frame.unwrap_or_default();
            match &mut self.road {
                FrameRoad::Convert(convert_frame) => convert_frame(frame, pixels, self.next_frame_index)?,
                FrameRoad::Copy => pixels.copy_from_slice(&frame[..pixels.len()]),
                FrameRoad::Resample(resampler) => {
                    resampler.resample(frame, &mut self.remapped)?;
                    precise_preview::copy_planar_rgb16_to_rows8(&self.remapped, pixels, self.width, self.height, false);
                }
                FrameRoad::Stabilize(stabilization) => {
                    stabilization.select_frame(self.next_frame_index)?;
                    stabilization.transform(frame, &mut self.remapped)?;
                    precise_preview::copy_planar_rgb16_to_rows8(&self.remapped, pixels, self.width, self.height, false);
                }
            }
        }

        self.next_frame_index += 1;
        throw_if_cancellation_requested(&self.cancellation_token)?;
        Ok(true)
    }

    /// The device branch of `ReadNextFrameCoreAsync`: the next picture of the device preview, or,
    /// after a failure the software can take over from, of the software session opened at
    /// `next_frame_index`.
    fn read_next_device_frame(&mut self, pixels: &mut [u8]) -> Result<bool> {
        let Some(device) = self.device.as_mut() else {
            return Err(Error::invalid_operation("The session has no device preview."));
        };
        if let Some(software_fallback) = device.software_fallback.as_mut() {
            return software_fallback.read_next_frame_core(pixels);
        }

        // A device preview that was disposed without a software session behind it (opening that
        // session failed): `ObjectDisposedException` in the C#.
        let Some(preview) = device.preview.as_mut() else {
            return Err(Error::invalid_operation("Cannot access a disposed object."));
        };
        let failure = match preview.read_next(pixels) {
            Ok(false) => {
                self.ended = true;
                return Ok(false);
            }
            Ok(true) => {
                self.next_frame_index += 1;
                throw_if_cancellation_requested(&self.cancellation_token)?;
                return Ok(true);
            }
            Err(failure) => failure,
        };

        // `catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)`.
        if failure.is_cancelled() {
            throw_if_cancellation_requested(&self.cancellation_token)?;
        }

        if !nvdec_mp4_preview::can_fall_back(&failure) {
            return Err(failure);
        }

        drop(device.preview.take());
        throw_if_cancellation_requested(&self.cancellation_token)?;
        // (The C# writes "Resuming video preview in software from frame ..." to the trace listeners.)
        let Some(open_fallback) = device.open_fallback.take() else {
            return Err(failure);
        };
        let software_fallback = device.software_fallback.insert(Box::new(open_fallback(self.next_frame_index)?));
        software_fallback.read_next_frame_core(pixels)
    }

    /// `ReadDecodedFrameAsync(frame)`: the reading thread fills the buffer.
    fn start_read(&mut self, buffer: Vec<u8>) {
        if let Some(requests) = &self.requests {
            // A reader that has gone answers no more; `recv` then reports it.
            let _ = requests.send(buffer);
        }
    }
}

impl Drop for VideoPlayback {
    /// `DisposeAsync`: stops decoding and releases the process and its video pipe.
    fn drop(&mut self) {
        if let Some(mut device) = self.device.take() {
            // Stops and disposes the device preview, then the software session that replaced it.
            if let Some(preview) = device.preview.take() {
                preview.stop();
                drop(preview);
            }

            drop(device.software_fallback.take());
            return;
        }

        if let Some(killer) = &self.killer {
            killer.kill();
        }
        // The reading thread ends its loop, waits for the process and the log, and closes the pipe.
        drop(self.requests.take());
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }

        if let Some(cancel_process) = self.cancel_process.take() {
            cancel_process.finish();
        }
    }
}

/// The body of the reading thread: waits for FFmpeg to open the channel, then fills each buffer
/// it is handed from the stream. When the stream ends (or the session is dropped) it waits for
/// the process and its log.
fn read_decoded_frames(
    channel: &mut RawVideoOutputChannel,
    mut process: FFmpegChild,
    error: Option<JoinHandle<String>>,
    requested: &Receiver<Vec<u8>>,
    answers: &Sender<DecodedRead>,
) {
    let mut stream = channel.open(&mut process);
    let mut error = error;
    let mut wait_for_exit = |process: &mut FFmpegChild| -> (Result<i32>, String) {
        let exit_code = process.wait();
        let message = error.take().and_then(|thread| thread.join().ok()).unwrap_or_default();
        (exit_code, message)
    };

    for mut buffer in requested {
        let mut count = 0;
        if let Some(input) = stream.as_mut() {
            while count < buffer.len() {
                match input.read(&mut buffer[count..]) {
                    Ok(0) => break,
                    Ok(read) => count += read,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    // On a broken pipe FFmpeg's exit status or the session token gives the reason.
                    Err(_) => break,
                }
            }
        }

        let ended = count < buffer.len();
        let exit = ended.then(|| wait_for_exit(&mut process));
        if answers.send(DecodedRead { buffer, count, exit }).is_err() || ended {
            break;
        }
    }

    // The session has been dropped (it killed the process first), or the stream has ended.
    drop(stream);
    let _ = wait_for_exit(&mut process);
}

/// The private `OpenAsync` of the C#: checks the arguments, then opens the session.
#[allow(clippy::too_many_arguments)]
fn open(
    source: &MediaInfo,
    settings: Option<&ConversionSettings>,
    range: &TrimRange,
    max_width_pixels: i32,
    theater: Option<TheaterPreview>,
    cancellation_token: &CancellationToken,
    source_lens: Option<&FactoryLensModel>,
    source_color: Option<&ColorTransform>,
    view: PlaybackView,
) -> Result<VideoPlayback> {
    crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;
    crate::api::Error::throw_if_less_than(source.width, 1, "source")?;
    crate::api::Error::throw_if_less_than(source.height, 1, "source")?;
    if source.is_still_image || cinema_raw_frame_source::is_cinema_raw(source) {
        return Err(Error::argument("Use an ordinary video clip for streaming video preview.", "source"));
    }
    if !source.frame_rate.is_valid() {
        return Err(Error::argument("A valid video frame rate is needed for playback.", "source"));
    }

    // `Task.Run(..., cancellationToken)` does not start its work under a cancelled token.
    throw_if_cancellation_requested(cancellation_token)?;
    let mut playback = open_core(source, settings, range, max_width_pixels, theater, source_lens, source_color, view, cancellation_token)?;
    // Theater forces Precise even if the user's VR projection is Fast. A Fast VR graph
    // already matched the right eye before handing RGB rows to this session.
    if let Some(settings) = settings.filter(|s| theater.is_some() || s.projection == ProjectionMode::Precise) {
        playback.eye_match = settings.projected_eye_match(theater.is_some_and(|view| view.mono()));
    }
    Ok(playback)
}

#[allow(clippy::too_many_arguments)]
fn open_core(
    source: &MediaInfo,
    settings: Option<&ConversionSettings>,
    range: &TrimRange,
    max_width_pixels: i32,
    theater: Option<TheaterPreview>,
    source_lens: Option<&FactoryLensModel>,
    source_color: Option<&ColorTransform>,
    view: PlaybackView,
    cancellation_token: &CancellationToken,
) -> Result<VideoPlayback> {
    let window = PreciseFrameWindow::create(source.frame_rate, range, source.video_time_base, source.video_start_time)?;
    if window.frame_count == Some(0) {
        return Err(Error::argument("The playback range contains no video frame.", "range"));
    }

    let Some(settings) = settings else {
        if matches!(view, PlaybackView::NativeFisheye) {
            if let Some(fisheye) = NativeFisheyePreview::try_create(source, source_lens, max_width_pixels) {
                let (converter, view_assist) =
                    r5c_mp4_source_preview::try_create_converter(source, source_lens, source_color, cancellation_token);
                let (width, height) = (fisheye.width(), fisheye.height());
                let device = match &converter {
                    None => None,
                    Some(converter) => NvdecMp4Preview::try_create(
                        source,
                        &window,
                        width,
                        height,
                        PreviewConverter::from(converter),
                        view_assist,
                        || Ok(Arc::new(fisheye.build_coordinate_map(cancellation_token)?)),
                        cancellation_token,
                    )?,
                };
                // The software session may be opened later, by the session around the device.
                let (clip, lens, color, token) = (source.clone(), source_lens.cloned(), source_color.cloned(), cancellation_token.clone());
                return open_mp4_playback(
                    source,
                    range,
                    &window,
                    width,
                    height,
                    device,
                    move |playback_window| open_native_fisheye_source(&clip, lens.as_ref(), color.as_ref(), fisheye, playback_window, &token),
                    cancellation_token,
                );
            }
        }

        if let Some(picture) = R5CMp4SourcePreview::try_create(source, source_lens, source_color, max_width_pixels, cancellation_token) {
            return open_mp4_source(picture, &window, cancellation_token);
        }

        let (width, height) = r5c_mp4_source_preview::get_size(source, max_width_pixels);
        let graph = preview_command_builder::build_sized_source_rgb_graph(
            width,
            height,
            &preview_command_builder::get_source_filter_prefix(source, source_lens, source_color)?,
        );
        return open_rgb(source, &window, width, height, &graph, cancellation_token);
    };

    let mut settings = ConversionSettings { trim: TrimRange::WHOLE_CLIP, ..settings.clone() };
    if let Some(preview) = &theater {
        settings = preview.prepare(source, &settings)?;
    }
    crate::api::Error::throw_if_any_error(&settings.validate(Some(source)))?;
    let purpose = if matches!(view, PlaybackView::Headset) {
        FilterGraphPurpose::headset_playback(max_width_pixels)?
    } else {
        FilterGraphPurpose::preview(max_width_pixels)?
    };
    let eye_size = filter_graph_builder::get_output_eye_size_pixels(&settings, purpose);
    let geometry = match &theater {
        Some(theater) => Some(theater.get_geometry(&settings, max_width_pixels)?),
        None => None,
    };
    let mono = theater.is_some_and(|theater| theater.mono());

    if settings.projection == ProjectionMode::Precise {
        if let Some(mut mp4_projection) =
            Mp4Projection::try_create(source, &settings, eye_size, geometry.as_ref(), mono, cancellation_token)?
        {
            let device = mp4_projection.try_open_device_preview(&window)?;
            let (width, height) = (mp4_projection.width(), mp4_projection.height());
            // The software session may be opened later, by the session around the device.
            let (clip, token) = (source.clone(), cancellation_token.clone());
            return open_mp4_playback(
                source,
                range,
                &window,
                width,
                height,
                device,
                move |playback_window| {
                    let mut mp4_projection = mp4_projection;
                    let source_frame_bytes = mp4_projection.source_frame_bytes();
                    VideoPlayback::new(
                        width,
                        height,
                        playback_window,
                        source_frame_bytes,
                        FrameRoad::Convert(Box::new(move |input, output, frame| mp4_projection.render(input, output, frame))),
                        0,
                        |target| r5c_mp4_source_preview::build_decode_arguments(&clip, playback_window, target),
                        &token,
                        true,
                    )
                },
                cancellation_token,
            );
        }
    }

    let lut_path = lut_provider::get_lut_path(&settings.color)?;
    let lut_expects_full = lut_provider::expects_full_range_code_values(&settings.color);

    if settings.projection == ProjectionMode::Fast {
        let graph = filter_graph_builder::build(source, &settings, purpose, lut_path.as_deref(), lut_expects_full)?;
        let graph_output_is_y_cb_cr = settings.projected_eye_match(mono).is_none()
            && lut_path.is_none() && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format));
        let rgb_graph =
            preview_command_builder::build_converted_rgb_graph(&graph, source.color_matrix.as_deref(), graph_output_is_y_cb_cr)?;
        return open_rgb(
            source,
            &window,
            if settings.is_single_fisheye { eye_size } else { eye_size.wrapping_mul(2) },
            eye_size,
            &rgb_graph,
            cancellation_token,
        );
    }

    // The C# dereferences the model (`settings.LensModel!`); validated precise settings carry one.
    let lens_model = settings
        .lens_model
        .as_ref()
        .ok_or_else(|| Error::invalid_operation("Precise projection needs settings that carry a lens model."))?;
    let (decode_width, decode_height) = precise_decode_size::get_decode_size_pixels(
        source,
        lens_model,
        match &geometry {
            None => eye_size,
            Some(geometry) => theater_preview::decode_eye_size(geometry),
        },
    );
    let format = PreciseFrameFormat::Rgb;
    let resampler = create_resampler(
        &settings,
        geometry.as_ref(),
        mono,
        eye_size,
        decode_width,
        decode_height,
        format,
        cancellation_token,
        None,
        None,
    )?;
    let timing =
        precise_decode_command::build_constant_rate_filter(source.frame_rate, window.seek_is_half_a_frame_early(), window.slot_grid_offset);
    let conversion = precise_preview::build_video_conversion(
        source,
        settings.lens_model.as_ref(),
        decode_width,
        decode_height,
        lut_path.as_deref(),
        lut_expects_full,
        lut_provider::shares_input_chroma_pairs(source, &settings.color),
    )?;
    let (output_width, output_height) = (resampler.output_width_pixels(), resampler.output_height_pixels());
    let (source_frame_bytes, output_frame_bytes) = (resampler.source_frame_bytes(), resampler.output_frame_bytes());
    let road = match &settings.stabilization {
        Some(path) => {
            let (settings, geometry, token) = (settings.clone(), geometry.clone(), cancellation_token.clone());
            FrameRoad::Stabilize(Box::new(PreciseStabilizedRemap::new(
                path.clone(),
                window.first_frame_index,
                resampler,
                Box::new(move |rotation, mask| {
                    create_resampler(
                        &settings,
                        geometry.as_ref(),
                        mono,
                        eye_size,
                        decode_width,
                        decode_height,
                        format,
                        &token,
                        Some(rotation),
                        mask,
                    )
                }),
            )))
        }
        None => FrameRoad::Resample(resampler),
    };
    VideoPlayback::new(
        output_width,
        output_height,
        &window,
        source_frame_bytes,
        road,
        output_frame_bytes,
        |target| {
            precise_decode_command::build(
                source,
                window.decoder_seek,
                None,
                &format!("{timing},{conversion}"),
                window.frame_count,
                format.pixel_format_name(),
                target,
                false,
            )
        },
        cancellation_token,
        false,
    )
}

/// The local function `CreateResampler` of `OpenCore`. (`rotation` and `mask` default to null.)
#[allow(clippy::too_many_arguments)]
fn create_resampler(
    settings: &ConversionSettings,
    geometry: Option<&TheaterGeometry>,
    mono: bool,
    eye_size: i32,
    decode_width: i32,
    decode_height: i32,
    format: PreciseFrameFormat,
    cancellation_token: &CancellationToken,
    rotation: Option<Rotation>,
    mask: Option<Rotation>,
) -> Result<FrameResampler> {
    let plans = match geometry {
        Some(projection) => precise_remap_requests::build_theater_plans(
            settings,
            projection,
            mono,
            decode_width,
            decode_height,
            cancellation_token,
            Some(RemapPlanCache::for_previews()),
            rotation,
            mask,
        )?,
        None => precise_remap_requests::build_plans(
            settings,
            eye_size,
            decode_width,
            decode_height,
            |request: &RemapEyeRequest| RemapPlanCache::for_previews().get_or_build(request, cancellation_token),
            rotation,
            mask,
            true,
        )?,
    };
    Ok(FrameResampler::new(&plans, format.black_levels(), 0, None)?)
}

/// `OpenMp4Playback`: a session around the device preview when there is one, whose fallback opens
/// the software session at the frame the device stopped at; else the software session.
#[allow(clippy::too_many_arguments)]
fn open_mp4_playback(
    source: &MediaInfo,
    range: &TrimRange,
    window: &PreciseFrameWindow,
    width: i32,
    height: i32,
    device: Option<NvdecMp4Preview>,
    open_software: impl FnOnce(&PreciseFrameWindow) -> Result<VideoPlayback> + Send + 'static,
    cancellation_token: &CancellationToken,
) -> Result<VideoPlayback> {
    let Some(device) = device else {
        return open_software(window);
    };

    let (frame_rate, frame_rate_fps, out) = (source.frame_rate, source.frame_rate_fps(), range.out);
    let (video_time_base, video_start_time, first_window) = (source.video_time_base, source.video_start_time, *window);
    Ok(VideoPlayback::new_device(
        width,
        height,
        window,
        device,
        Box::new(move |first_frame| {
            if first_frame == first_window.first_frame_index {
                return open_software(&first_window);
            }

            open_software(&PreciseFrameWindow::create(
                frame_rate,
                &TrimRange::new(Some(TimeSpan::from_seconds(first_frame as f64 / frame_rate_fps)), out),
                video_time_base,
                video_start_time,
            )?)
        }),
        cancellation_token,
    ))
}

fn open_rgb(
    source: &MediaInfo,
    window: &PreciseFrameWindow,
    width: i32,
    height: i32,
    graph: &str,
    cancellation_token: &CancellationToken,
) -> Result<VideoPlayback> {
    let decoded_bytes = width.checked_mul(height).and_then(|size| size.checked_mul(3)).ok_or(Error::Overflow)?;
    VideoPlayback::new(
        width,
        height,
        window,
        decoded_bytes as usize,
        FrameRoad::Copy,
        0,
        |target| Ok(preview_command_builder::build_playback_arguments(source, window, graph, target)),
        cancellation_token,
        false,
    )
}

/// A session that shows the developed source view of an R5 C MP4 clip.
pub(crate) fn open_mp4_source(
    mut picture: R5CMp4SourcePreview,
    window: &PreciseFrameWindow,
    cancellation_token: &CancellationToken,
) -> Result<VideoPlayback> {
    let (width, height, source_frame_bytes) = (picture.width(), picture.height(), picture.source_frame_bytes());
    // The picture moves into the session's converter; its command line needs the clip alone
    // (`picture.BuildDecodeArguments(window, target)` in the C#).
    let source = picture.source().clone();
    VideoPlayback::new(
        width,
        height,
        window,
        source_frame_bytes,
        FrameRoad::Convert(Box::new(move |input, output, _| picture.convert(input, output))),
        0,
        |target| r5c_mp4_source_preview::build_decode_arguments(&source, window, target),
        cancellation_token,
        false,
    )
}

/// A session that shows the two physical fisheye halves of an R5 C MP4 clip.
pub(crate) fn open_native_fisheye_source(
    source: &MediaInfo,
    lens: Option<&FactoryLensModel>,
    color: Option<&ColorTransform>,
    preview: NativeFisheyePreview,
    window: &PreciseFrameWindow,
    cancellation_token: &CancellationToken,
) -> Result<VideoPlayback> {
    let rgb_bytes = source.width.checked_mul(source.height).and_then(|size| size.checked_mul(3)).ok_or(Error::Overflow)? as usize;
    let (width, height) = (preview.width(), preview.height());
    let token = cancellation_token.clone();
    if let Some(mut picture) = R5CMp4SourcePreview::try_create(source, lens, color, source.width, cancellation_token) {
        // The local function `OpenConverted` of the C#.
        let decoded_bytes = picture.source_frame_bytes();
        let mut rgb = vec![0_u8; rgb_bytes];
        return VideoPlayback::new(
            width,
            height,
            window,
            decoded_bytes,
            FrameRoad::Convert(Box::new(move |input, output, _| {
                picture.convert(input, &mut rgb)?;
                Ok(preview.render(&rgb, output, &token)?)
            })),
            0,
            |target| r5c_mp4_source_preview::build_decode_arguments(source, window, target),
            cancellation_token,
            false,
        );
    }

    let graph = preview_command_builder::build_sized_source_rgb_graph(
        source.width,
        source.height,
        &preview_command_builder::get_source_filter_prefix(source, lens, color)?,
    );
    VideoPlayback::new(
        width,
        height,
        window,
        rgb_bytes,
        FrameRoad::Convert(Box::new(move |input, output, _| Ok(preview.render(input, output, &token)?))),
        0,
        |target| Ok(preview_command_builder::build_playback_arguments(source, window, &graph, target)),
        cancellation_token,
        false,
    )
}
