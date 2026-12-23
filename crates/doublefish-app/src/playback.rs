//! Playback of the preview: the frame loops of `MainWindow.Playback.cs` and the look-ahead
//! buffer of `MainWindow.RawPlaybackQueue.cs` as one blocking function for a worker thread. Frames
//! are handed to the window through a callback; the window shows the newest one.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{sync_channel, RecvTimeoutError};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use doublefish_core::api::{
    CinemaRawPreviewScale, ColorTransform, ConversionSettings, FactoryLensModel, MediaInfo, TheaterCrop, TrimRange,
    VideoOutputLayout,
};
use doublefish_core::ffmpeg::cinema_raw_playback::{CinemaRawPlayback, PredictNextPlaybackFrame};
use doublefish_core::ffmpeg::video_playback::VideoPlayback;
use doublefish_core::{CancellationToken, CancellationTokenSource};

use crate::export_panel::ExportPanelState;
use crate::preview::{source_preview_color, AppError, DisplayPicture};
use crate::session::{seek_time, ClipSession, ColourModel, PreviewView};

#[derive(Clone, Debug)]
pub enum PlaybackSource {
    Projected { settings: Box<ConversionSettings>, fast_headset_playback: bool },
    Source { lens: Option<Box<FactoryLensModel>>, color: ColorTransform, native_fisheye: bool },
    Theater { settings: Box<ConversionSettings>, layout: VideoOutputLayout, crop: TheaterCrop },
    Raw {
        settings: Box<ConversionSettings>,
        fisheye: bool,
        scale: CinemaRawPreviewScale,
        theater: Option<(VideoOutputLayout, TheaterCrop)>,
        optical_lens: Option<Box<FactoryLensModel>>,
        /// `UseNativeFisheyePreview`: the sensor view at a native width.
        native_fisheye: bool,
        /// `WantsNativeQuarterPreview`: the projected view at 2048 px, processed at Quarter scale.
        wants_native_quarter: bool,
        /// `NativePreviewWidth == 8192`: the Full width of an 8K clip is selected.
        native_width_8192: bool,
    },
}

#[derive(Clone, Debug)]
pub struct PlaybackRequest {
    pub media: MediaInfo,
    pub source: PlaybackSource,
    /// Seconds: where playback starts, the position of the last frame, and where it ends.
    pub start: f64,
    pub last: f64,
    pub end: f64,
    pub width: i32,
    pub frame_seconds: f64,
}

impl PlaybackSource {
    pub fn is_spherical(&self) -> bool {
        matches!(self, Self::Projected { .. } | Self::Raw { fisheye: false, theater: None, .. })
    }
}

#[derive(Clone, Debug)]
pub enum PlaybackEvent {
    /// A frame to show and the timeline position it belongs to. The first one starts the clock.
    Frame { position: f64, picture: DisplayPicture },
    Finished,
    Failed(AppError),
}

/// What Play needs to know, or `None` with the position to seek to when the range holds no frame
/// (`TogglePlayback` up to `StopPreview`).
pub fn build_request(
    session: &ClipSession,
    colour: &ColourModel,
    export: &ExportPanelState,
    view: &PreviewView,
) -> Result<Result<PlaybackRequest, f64>, String> {
    let show_source = view.show_source;
    let raw = session.clip.is_cinema_raw;
    let settings = if show_source && !raw { None } else { Some(session.read_settings(false, colour, export, view)?) };
    let (first, last, end) = session.playback_bounds();
    let start = if session.timeline < first || session.timeline >= last { first } else { session.timeline };
    if last <= first {
        return Ok(Err(first));
    }

    let theater = session.video_theater_preview(view, export);
    let source = match settings {
        Some(settings) if raw => PlaybackSource::Raw {
            fisheye: show_source,
            scale: view.processing_scale(&settings),
            theater: theater.then_some((export.video_layout, export.video_crop)),
            optical_lens: session.raw_optical_lens().cloned().map(Box::new),
            native_fisheye: session.use_native_fisheye_preview(view, export),
            wants_native_quarter: !show_source
                && session.preview_width(view, export) == CinemaRawPlayback::FIXED_QUARTER_PROJECTION_WIDTH
                && view.processing_scale(&settings) == CinemaRawPreviewScale::Quarter,
            native_width_8192: session.native_preview_width(view, export) == Some(8192),
            settings: Box::new(settings),
        },
        Some(settings) if theater => {
            PlaybackSource::Theater { settings: Box::new(settings), layout: export.video_layout, crop: export.video_crop }
        }
        Some(settings) => PlaybackSource::Projected {
            settings: Box::new(settings),
            fast_headset_playback: session.fast_headset_playback(view, export),
        },
        None => PlaybackSource::Source {
            lens: session.clip.camera_attitude_source().cloned().map(Box::new),
            color: source_preview_color(session, colour)?,
            native_fisheye: session.use_native_fisheye_preview(view, export),
        },
    };
    Ok(Ok(PlaybackRequest {
        media: session.clip.media.clone(),
        source,
        start,
        last,
        end,
        width: session.preview_width(view, export),
        frame_seconds: session.frame_seconds(),
    }))
}

/// Sleeps until `deadline`, waking early when cancelled. False when cancelled.
fn wait_until(deadline: Instant, cancellation: &CancellationToken) -> bool {
    loop {
        if cancellation.is_cancellation_requested() {
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(8)));
    }
}

fn cancelled() -> AppError {
    AppError { message: "The operation was canceled.".to_owned(), details: None, cancelled: true }
}

/// Plays the range. Emits frames at their times, then `Finished`, or `Failed` (not when cancelled).
pub fn run(request: &PlaybackRequest, cancellation: &CancellationToken, emit: &mut (dyn FnMut(PlaybackEvent) + Send)) {
    let result = match &request.source {
        PlaybackSource::Raw { settings, fisheye, scale, theater, optical_lens, native_fisheye, wants_native_quarter, native_width_8192 } => {
            let views = (*fisheye, *native_fisheye, *wants_native_quarter, *native_width_8192);
            play_raw_frames(request, settings, views, *scale, *theater, optical_lens.as_deref(), cancellation, emit)
        }
        _ => play_frames(request, cancellation, emit),
    };
    match result {
        Ok(()) => emit(PlaybackEvent::Finished),
        Err(error) if error.cancelled || cancellation.is_cancellation_requested() => {}
        Err(error) => emit(PlaybackEvent::Failed(error)),
    }
}

/// `PlayFramesAsync`.
fn play_frames(
    request: &PlaybackRequest,
    cancellation: &CancellationToken,
    emit: &mut dyn FnMut(PlaybackEvent),
) -> Result<(), AppError> {
    let media = &request.media;
    let range = TrimRange::new(Some(seek_time(request.start)), Some(seek_time(request.end)));
    let mut session = match &request.source {
        PlaybackSource::Source { lens, color, native_fisheye } => {
            VideoPlayback::open_source(media, lens.as_deref(), &range, request.width, cancellation, Some(color), *native_fisheye)?
        }
        PlaybackSource::Theater { settings, layout, crop } => {
            VideoPlayback::open_theater(media, settings, &range, request.width, *layout, *crop, cancellation)?
        }
        PlaybackSource::Projected { settings, fast_headset_playback: true } => {
            VideoPlayback::open_headset(media, settings, &range, request.width, cancellation)?
        }
        PlaybackSource::Projected { settings, .. } => VideoPlayback::open(media, Some(settings), &range, request.width, cancellation)?,
        PlaybackSource::Raw { .. } => unreachable!("RAW clips play through play_raw_frames"),
    };
    let (width, height) = (session.width() as usize, session.height() as usize);
    let mut pixels = vec![0_u8; width * height * 3];
    let frame_seconds = request.frame_seconds;
    let mut frame = session.first_frame_index();
    let last = (request.end / frame_seconds - 1e-8).ceil() as i64 - 1;
    let first_position = frame as f64 * frame_seconds;
    let mut clock: Option<Instant> = None;
    let mut skipped = 0;
    // FFmpeg has already projected both eyes before it writes a Fast headset frame.
    // Passing an empty buffer here still waits for the full picture. Publish it to
    // the latest-frame presenter so a brief clock delay doesn't discard the next two.
    let preprojected_headset = matches!(request.source, PlaybackSource::Projected { fast_headset_playback: true, .. });

    loop {
        let position = frame as f64 * frame_seconds;
        // Drop a bounded number of late frames so a slow decoder still updates the viewer.
        let skip = clock.is_some_and(|clock| {
            !preprojected_headset && skipped < 2 && frame < last && position + frame_seconds < first_position + clock.elapsed().as_secs_f64()
        });
        if !session.read_next_frame(if skip { &mut [] } else { &mut pixels })? {
            break;
        }
        frame += 1;
        if skip {
            skipped += 1;
            continue;
        }
        skipped = 0;

        let picture = eframe::egui::ColorImage::from_rgb([width, height], &pixels).into();
        if let Some(clock) = clock {
            if !wait_until(clock + Duration::from_secs_f64((position - first_position).max(0.0)), cancellation) {
                return Err(cancelled());
            }
        }
        if cancellation.is_cancellation_requested() {
            return Err(cancelled());
        }
        emit(PlaybackEvent::Frame { position, picture });
        clock.get_or_insert_with(Instant::now);
    }

    let Some(clock) = clock else {
        return Err(AppError::message("FFmpeg found no video frames in this playback range."));
    };
    if !wait_until(clock + Duration::from_secs_f64((request.end - first_position).max(0.0)), cancellation) {
        return Err(cancelled());
    }
    Ok(())
}

/// The presenter starts and waits on this clock. The renderer can read it concurrently.
trait PlaybackClock: Sync {
    fn start(&self);

    /// `clock.Elapsed`; `None` until the first frame was shown (`!clock.IsRunning`).
    fn elapsed(&self) -> Option<f64>;

    /// Waits until `seconds` after the start of the clock (at once when it does not run or the
    /// time has passed). False when cancelled.
    fn wait_until(&self, seconds: f64, cancellation: &CancellationToken) -> bool;
}

#[derive(Default)]
struct Clock(OnceLock<Instant>);

impl PlaybackClock for Clock {
    fn start(&self) {
        self.0.get_or_init(Instant::now);
    }

    fn elapsed(&self) -> Option<f64> {
        self.0.get().map(|started| started.elapsed().as_secs_f64())
    }

    fn wait_until(&self, seconds: f64, cancellation: &CancellationToken) -> bool {
        match self.0.get() {
            Some(started) => wait_until(*started + Duration::from_secs_f64(seconds.max(0.0)), cancellation),
            None => !cancellation.is_cancellation_requested(),
        }
    }
}

/// `MaxReadyRawFrames`.
const MAX_READY_RAW_FRAMES: i64 = 12;
/// `RawPlaybackBufferBytes`.
const RAW_PLAYBACK_BUFFER_BYTES: i64 = 48 * 1024 * 1024;

/// `GetRawPlaybackBufferCapacity`: the pictures rendered ahead of the one on screen.
fn raw_playback_buffer_capacity(frame_bytes: usize, frame_count: i64) -> usize {
    frame_count.min(MAX_READY_RAW_FRAMES.min(RAW_PLAYBACK_BUFFER_BYTES / frame_bytes.max(1) as i64)).max(0) as usize
}

/// `TryAllocateNativeRawPlaybackSpare`: `None` when the memory is not there; playback then
/// continues on the unbuffered resident route.
fn try_allocate_frame(frame_bytes: usize) -> Option<Vec<u8>> {
    let mut frame = Vec::new();
    frame.try_reserve_exact(frame_bytes).ok()?;
    frame.resize(frame_bytes, 0);
    Some(frame)
}

/// For the check run: the buffers of the last look-ahead playback and the frames it showed.
static LOOKAHEAD_CAPACITY: AtomicI64 = AtomicI64::new(0);
static LOOKAHEAD_FRAMES: AtomicI64 = AtomicI64::new(0);

/// `ReadyRawFrame`.
struct ReadyRawFrame {
    index: i64,
    pixels: Vec<u8>,
}

/// `PlayRawFramesAsync`: plays a Cinema RAW Light clip. With a session that develops two frames
/// ahead (`HasTwoFrameLookahead`), frames are rendered before their time comes and shown at it;
/// otherwise each frame is developed when its time comes and late frames are skipped.
#[allow(clippy::too_many_arguments)]
fn play_raw_frames(
    request: &PlaybackRequest,
    settings: &ConversionSettings,
    (fisheye, native_fisheye, wants_native_quarter, native_width_8192): (bool, bool, bool, bool),
    scale: CinemaRawPreviewScale,
    theater: Option<(VideoOutputLayout, TheaterCrop)>,
    optical_lens: Option<&FactoryLensModel>,
    cancellation: &CancellationToken,
    emit: &mut (dyn FnMut(PlaybackEvent) + Send),
) -> Result<(), AppError> {
    let media = &request.media;
    let frame_seconds = request.frame_seconds;
    let first_frame = CinemaRawPlayback::preview_frame_index(media, seek_time(request.start));
    let last_frame = CinemaRawPlayback::preview_frame_index(media, seek_time(request.last));
    let end_of_frames = last_frame + 1;
    let first_position = first_frame as f64 * frame_seconds;
    let native_quarter = theater.is_none()
        && wants_native_quarter
        && CinemaRawPlayback::can_open_fixed_quarter_projection(media, settings, optical_lens, cancellation)?;
    let mut session = match theater {
        Some((layout, crop)) => CinemaRawPlayback::open_theater(media, settings, request.width, layout, crop, scale, optical_lens)?,
        None if native_quarter => {
            CinemaRawPlayback::open_fixed_quarter_projection_in_order(media, settings, optical_lens, Some(end_of_frames))?
        }
        None if native_fisheye => {
            CinemaRawPlayback::open_native_fisheye_viewer(media, settings, request.width, scale, optical_lens, true)?
        }
        None => CinemaRawPlayback::open_for_playback(media, settings, request.width, fisheye, scale, optical_lens)?,
    };
    let (width, height) = (session.width() as usize, session.height() as usize);
    let clock = Clock::default();
    let frame_on_clock = |elapsed: f64| first_frame + (elapsed / frame_seconds).floor() as i64;

    // `Present`: shows a frame; the first one starts the clock (and with it the sound).
    let mut present = |index: i64, rgb: &[u8]| -> Result<(), AppError> {
        if cancellation.is_cancellation_requested() {
            return Err(cancelled());
        }
        let picture = eframe::egui::ColorImage::from_rgb([width, height], rgb).into();
        emit(PlaybackEvent::Frame { position: index as f64 * frame_seconds, picture });
        clock.start();
        Ok(())
    };

    let can_buffer = theater.is_none() && scale == CinemaRawPreviewScale::Full;
    let native_two_buffers = native_width_8192 && (width, height) == (8192, 4096);
    let mut frame = first_frame;
    let mut pixels = Vec::new();
    loop {
        let position = frame as f64 * frame_seconds;
        // `PredictNextFrame`: the frame the clock will ask for after this one.
        let mut predict = |current: i64, device_tail: doublefish_core::TimeSpan| -> Option<i64> {
            if current >= last_frame {
                return None;
            }
            Some(match clock.elapsed() {
                None => current + 1,
                Some(elapsed) => last_frame.min((current + 1).max(frame_on_clock(elapsed + device_tail.total_seconds()))),
            })
        };
        pixels.resize(width * height * 3, 0);
        session.render_for_playback_into(seek_time(position), &mut pixels, &mut predict, cancellation, Some(end_of_frames))?;
        let mut render_before_deadline = native_quarter || session.has_two_frame_lookahead();
        let mut capacity = 0;
        let mut native_spare = None;
        if can_buffer && frame == first_frame && session.has_two_frame_lookahead() {
            if native_two_buffers {
                if first_frame < last_frame {
                    native_spare = try_allocate_frame(pixels.len());
                }
                if native_spare.is_some() {
                    capacity = 2;
                }
            } else {
                capacity = raw_playback_buffer_capacity(pixels.len(), end_of_frames - first_frame);
            }
        }
        if capacity > 1 {
            frame = present_buffered_raw_frames(
                &mut session,
                (first_frame, last_frame),
                frame_seconds,
                std::mem::take(&mut pixels),
                capacity,
                &clock,
                &mut present,
                cancellation,
                native_spare,
            )?;
            render_before_deadline = session.has_two_frame_lookahead();
        } else {
            if render_before_deadline && !clock.wait_until((frame - first_frame) as f64 * frame_seconds, cancellation) {
                return Err(cancelled());
            }
            present(frame, &pixels)?;
        }

        if frame == last_frame {
            if !clock.wait_until(request.end - first_position, cancellation) {
                return Err(cancelled());
            }
            return Ok(());
        }

        let next = frame + 1;
        if !render_before_deadline && !clock.wait_until((next - first_frame) as f64 * frame_seconds, cancellation) {
            return Err(cancelled());
        }
        frame = last_frame.min(next.max(frame_on_clock(clock.elapsed().unwrap_or(0.0))));
    }
}

/// What the look-ahead buffer asks of a playback session (`CinemaRawPlayback`; a stand-in in the tests).
trait LookaheadSession {
    /// `RenderForPlaybackIntoAsync`.
    fn render_into(
        &mut self,
        time: doublefish_core::TimeSpan,
        destination: &mut [u8],
        predict: PredictNextPlaybackFrame<'_>,
        cancellation: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<(), AppError>;

    /// `HasTwoFrameLookahead`.
    fn has_two_frame_lookahead(&self) -> bool;

    /// `DiscardPlaybackPrefetchAsync`.
    fn discard_prefetch(&mut self) -> Result<(), AppError>;
}

impl LookaheadSession for CinemaRawPlayback {
    fn render_into(
        &mut self,
        time: doublefish_core::TimeSpan,
        destination: &mut [u8],
        predict: PredictNextPlaybackFrame<'_>,
        cancellation: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<(), AppError> {
        Ok(self.render_for_playback_into(time, destination, predict, cancellation, end_frame_exclusive)?)
    }

    fn has_two_frame_lookahead(&self) -> bool {
        CinemaRawPlayback::has_two_frame_lookahead(self)
    }

    fn discard_prefetch(&mut self) -> Result<(), AppError> {
        Ok(self.discard_playback_prefetch()?)
    }
}

/// `PresentBufferedRawFramesAsync` (`MainWindow.RawPlaybackQueue.cs`): this thread renders
/// frames ahead into a fixed set of buffers while a second thread shows each at its time. Returns
/// the last frame shown: the last frame of the range, or the frame after which the session lost
/// its look-ahead and the caller continues without buffering.
///
/// The C# renders on a worker task and presents on the dispatcher; here the session stays with
/// the calling thread (it is the renderer) and the presenter is the second thread.
#[allow(clippy::too_many_arguments)]
fn present_buffered_raw_frames(
    session: &mut dyn LookaheadSession,
    (first, last): (i64, i64),
    frame_seconds: f64,
    first_pixels: Vec<u8>,
    capacity: usize,
    clock: &impl PlaybackClock,
    present: &mut (dyn FnMut(i64, &[u8]) -> Result<(), AppError> + Send),
    cancellation: &CancellationToken,
    native_spare: Option<Vec<u8>>,
) -> Result<i64, AppError> {
    if cancellation.is_cancellation_requested() {
        return Err(cancelled());
    }
    let (free_sender, free) = sync_channel::<Vec<u8>>(capacity);
    let (ready_sender, ready) = sync_channel::<ReadyRawFrame>(capacity);
    // Set when the buffers were filled once, or the renderer ended.
    let buffered = (Mutex::new(false), Condvar::new());
    let set_buffered = || {
        *buffered.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        buffered.1.notify_all();
    };
    let stop = CancellationTokenSource::new();
    let stop_token = stop.token();
    let clock_floor = AtomicI64::new(first);
    let show_first_immediately = native_spare.is_some();
    let current_clock_frame = || first + (clock.elapsed().unwrap_or(0.0) / frame_seconds).floor() as i64;

    // The buffers: the first picture owns one, the others wait to be rendered into.
    let frame_bytes = first_pixels.len();
    LOOKAHEAD_CAPACITY.store(capacity as i64, Ordering::Relaxed);
    match native_spare {
        Some(spare) => drop(free_sender.try_send(spare)),
        None => {
            for _ in 1..capacity {
                drop(free_sender.try_send(vec![0_u8; frame_bytes]));
            }
        }
    }
    let exceeded = || AppError::message("The RAW playback buffer exceeded its slot count.");
    ready_sender.try_send(ReadyRawFrame { index: first, pixels: first_pixels }).map_err(|_| exceeded())?;

    let (presented, rendered) = std::thread::scope(|scope| {
        // The presenter: shows each ready frame at its time and hands its buffer back.
        let (buffered, stop, clock_floor) = (&buffered, &stop, &clock_floor);
        let present = &mut *present;
        let presenter = scope.spawn(move || -> Result<i64, AppError> {
            let (free_sender, ready) = (free_sender, ready);
            let outcome = (|| {
                // The native first picture already owns a complete slot: show it while its spare is filled.
                if !show_first_immediately {
                    let mut filled = buffered.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    while !*filled {
                        if cancellation.is_cancellation_requested() {
                            return Err(cancelled());
                        }
                        filled = buffered.1.wait_timeout(filled, Duration::from_millis(8)).unwrap_or_else(std::sync::PoisonError::into_inner).0;
                    }
                }
                let mut waiting: Option<ReadyRawFrame> = None;
                let mut last_presented = first;
                loop {
                    let mut frame = match waiting.take() {
                        Some(frame) => frame,
                        None => match ready.recv_timeout(Duration::from_millis(8)) {
                            Ok(frame) => frame,
                            Err(RecvTimeoutError::Timeout) if cancellation.is_cancellation_requested() => return Err(cancelled()),
                            Err(RecvTimeoutError::Timeout) => continue,
                            Err(RecvTimeoutError::Disconnected) => return Ok(last_presented),
                        },
                    };
                    let release = |frame: ReadyRawFrame| {
                        free_sender.try_send(frame.pixels).map_err(|_| AppError::message("A RAW playback buffer was returned twice."))
                    };
                    if clock.elapsed().is_some() {
                        if !clock.wait_until((frame.index - first) as f64 * frame_seconds, cancellation) {
                            return Err(cancelled());
                        }
                        // `TakeNewestDue`: the wait can overrun; show the newest frame whose time has come.
                        let due = last.min(current_clock_frame());
                        loop {
                            match ready.try_recv() {
                                Ok(next) if next.index <= due => {
                                    // A dropped frame's buffer goes back at once (the renderer may have ended).
                                    let _ = release(std::mem::replace(&mut frame, next));
                                }
                                Ok(next) => {
                                    waiting = Some(next);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    if cancellation.is_cancellation_requested() {
                        return Err(cancelled());
                    }
                    present(frame.index, &frame.pixels)?;
                    LOOKAHEAD_FRAMES.fetch_add(1, Ordering::Relaxed);
                    last_presented = frame.index;
                    clock_floor.store(last.min((frame.index + 1).max(current_clock_frame())), Ordering::SeqCst);
                    // The renderer may have ended and dropped its end: the buffer is then not needed.
                    let _ = release(frame);
                }
            })();
            // Ends a render in progress and a wait for a free buffer.
            stop.cancel();
            outcome
        });

        // The renderer (`ProduceAsync`).
        let rendered = (|| -> Result<(), AppError> {
            let mut predict = |index: i64, _device_tail: doublefish_core::TimeSpan| -> Option<i64> {
                (index < last).then(|| last.min((index + 1).max(clock_floor.load(Ordering::SeqCst))))
            };
            let mut next = first + 1;
            while next <= last {
                let mut destination = loop {
                    match free.recv_timeout(Duration::from_millis(8)) {
                        Ok(destination) => break destination,
                        Err(RecvTimeoutError::Timeout) if stop_token.is_cancellation_requested() => return Ok(()),
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                };
                let index = next.max(clock_floor.load(Ordering::SeqCst));
                let time = seek_time(index as f64 * frame_seconds);
                let outcome = session.render_into(time, &mut destination, &mut predict, &stop_token, Some(last + 1));
                if stop_token.is_cancellation_requested() {
                    return Ok(());
                }
                outcome?;
                ready_sender.try_send(ReadyRawFrame { index, pixels: destination }).map_err(|_| exceeded())?;
                if index - first + 1 == capacity as i64 {
                    set_buffered();
                }
                // The successful fallback picture belongs to this index. The caller can continue in software.
                if !session.has_two_frame_lookahead() {
                    break;
                }
                next = index + 1;
            }
            Ok(())
        })();
        // `ready.Writer.TryComplete` and `buffered.TrySetResult`.
        drop(ready_sender);
        set_buffered();
        let presented = presenter.join().unwrap_or_else(|_| Err(AppError::message("The playback stopped unexpectedly.")));
        (presented, rendered)
    });
    // A renderer waiting for a buffer slot can still own speculative decodes.
    let discarded = session.discard_prefetch();
    rendered?;
    let presented = presented?;
    discarded?;
    Ok(presented)
}

/// `--smoke-playback <clip> [--source] [--raw-scale full|half|quarter] [--width 640|1000|1600|2048|full|half|quarter]
/// [--headset-width 1920|2880|3840] [--start <s>] [--seconds <n>] [--cpu] [--quick] [--user-settings]`: opens the clip as the window does, plays the specified range
/// and prints how many frames were shown, how evenly, and whether the look-ahead buffer was used.
pub fn smoke(arguments: &[String]) -> Result<(), String> {
    use crate::app::AppState;
    use crate::session::PreviewWidthChoice;

    let clip_path = arguments.first().ok_or("Usage: doublefish-app --smoke-playback <clip> [options]")?;
    let clip_path = std::path::absolute(clip_path).map_err(|error| error.to_string())?.to_string_lossy().into_owned();
    let option = |name: &str| arguments.iter().position(|argument| argument == name).and_then(|index| arguments.get(index + 1)).cloned();
    let flag = |name: &str| arguments.iter().any(|argument| argument == name);
    let seconds: f64 = option("--seconds").and_then(|text| text.parse().ok()).unwrap_or(2.0);
    let start: f64 = option("--start").and_then(|text| text.parse().ok()).unwrap_or(0.0);

    // `--user-settings` reads the user's preferences (the RAW colour source decides which
    // developer a CRM clip gets); nothing is written back.
    let mut preferences =
        if flag("--user-settings") { crate::preferences::AppPreferences::load() } else { crate::preferences::AppPreferences::default() };
    preferences.cpu_image_processing = flag("--cpu");
    preferences.quick_raw_development = Some(flag("--quick"));
    let mut state = AppState::new(None, preferences);
    crate::menus::initialize_raw_colour(&mut state);
    println!(
        "RAW colour: {:?} · device: {}",
        doublefish_core::color::raw_color_tables::source(),
        doublefish_core::gpu::device_description().unwrap_or_else(|| "none".to_owned())
    );
    let wait = |state: &mut AppState, what: &str, limit: u64, done: &dyn Fn(&AppState) -> bool| -> Result<(), String> {
        let started = Instant::now();
        loop {
            state.handle_events();
            state.tick();
            if done(state) {
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(limit) {
                return Err(format!("Timed out while {what}. Status: {}", state.status));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    };

    state.load_clip(&clip_path);
    wait(&mut state, "opening the clip", 300, &|state| !state.is_opening())?;
    wait(&mut state, "analyzing the alignment", 900, &|state| !state.corrections.is_analyzing_parallax())?;
    wait(&mut state, "rendering the preview", 600, &|state| {
        state.status == "Preview ready" || state.preview_hint.as_deref() == Some("No preview available")
    })?;
    println!("opened: {}", state.clip_details);

    state.view.show_source = flag("--source");
    state.view.raw_scale = match option("--raw-scale").as_deref() {
        Some("half") => CinemaRawPreviewScale::Half,
        Some("quarter") => CinemaRawPreviewScale::Quarter,
        _ => CinemaRawPreviewScale::Full,
    };
    state.view.width = match option("--width").as_deref() {
        Some("640") => PreviewWidthChoice::Px640,
        Some("1600") => PreviewWidthChoice::Px1600,
        Some("2048") => PreviewWidthChoice::Raw2048,
        Some("full") => PreviewWidthChoice::Full,
        Some("half") => PreviewWidthChoice::Half,
        Some("quarter") => PreviewWidthChoice::Quarter,
        _ => PreviewWidthChoice::Px1000,
    };
    if let Some(width) = option("--headset-width") {
        state.view.headset_width = match width.as_str() {
            "1920" => Some(1920),
            "2880" => Some(2880),
            "3840" => Some(3840),
            _ => return Err("Use --headset-width 1920, 2880, or 3840.".into()),
        };
    }
    let frame_seconds = {
        let session = state.session.as_mut().ok_or_else(|| format!("The clip did not open: {}", state.status))?;
        session.timeline = start;
        session.trim_start = crate::session::format_trim_seconds(start);
        session.trim_end = crate::session::format_trim_seconds(start + seconds);
        session.frame_seconds()
    };
    crate::raw_development::sync(&mut state);

    LOOKAHEAD_CAPACITY.store(0, Ordering::Relaxed);
    LOOKAHEAD_FRAMES.store(0, Ordering::Relaxed);
    state.toggle_playback();
    if !state.is_playing() {
        return Err(format!("Playback did not start: {}", state.status));
    }
    let pressed = Instant::now();
    let mut shown: Vec<(f64, f64)> = Vec::new();
    let mut version = state.picture_version;
    let mut size = (0, 0);
    while state.is_playing() {
        state.handle_events();
        state.tick();
        if state.picture_version != version {
            version = state.picture_version;
            if let (Some(session), Some(picture)) = (&state.session, &state.picture) {
                shown.push((pressed.elapsed().as_secs_f64(), session.timeline));
                size = (picture.width(), picture.height());
            }
        }
        if pressed.elapsed() > Duration::from_secs(900) {
            return Err(format!("Timed out while playing. Status: {}", state.status));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let total = pressed.elapsed().as_secs_f64();
    let first = shown.first().copied().unwrap_or_default();
    let last = shown.last().copied().unwrap_or_default();
    let positions: std::collections::BTreeSet<i64> = shown.iter().map(|(_, position)| (position / frame_seconds).round() as i64).collect();
    let longest_gap = shown.windows(2).map(|pair| pair[1].0 - pair[0].0).fold(0.0, f64::max);
    // How far the picture ran behind the clock that the first frame started.
    let lateness = shown.iter().map(|(time, position)| (time - first.0) - (position - first.1)).fold(0.0, f64::max);
    println!(
        "playback: {} after {total:.2} s · first frame after {:.2} s · {} × {} · {} frames shown ({} of the {} in the range) · last position {:.3} s",
        state.status,
        first.0,
        size.0,
        size.1,
        shown.len(),
        positions.len(),
        (seconds / frame_seconds - 1e-8).ceil() as i64,
        last.1
    );
    println!(
        "timing: {:.1} frames per second shown · longest gap {:.0} ms · latest frame {:.0} ms behind the clock",
        if last.0 > first.0 { (shown.len() - 1) as f64 / (last.0 - first.0) } else { 0.0 },
        longest_gap * 1000.0,
        lateness * 1000.0
    );
    println!(
        "look-ahead: {} buffers · {} frames shown from the buffer",
        LOOKAHEAD_CAPACITY.load(Ordering::Relaxed),
        LOOKAHEAD_FRAMES.load(Ordering::Relaxed)
    );
    if let Some(details) = &state.status_tooltip {
        println!("status details: {details}");
    }
    if state.status != "Playback finished" {
        return Err(format!("Playback ended with: {}", state.status));
    }
    println!("smoke-playback: ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait advances to the requested time once that frame is ready to be presented.
    #[derive(Default)]
    struct ManualClock(Mutex<Option<f64>>);

    impl PlaybackClock for ManualClock {
        fn start(&self) {
            self.0.lock().unwrap().get_or_insert(0.0);
        }

        fn elapsed(&self) -> Option<f64> {
            *self.0.lock().unwrap()
        }

        fn wait_until(&self, seconds: f64, cancellation: &CancellationToken) -> bool {
            if cancellation.is_cancellation_requested() {
                return false;
            }
            if let Some(elapsed) = self.0.lock().unwrap().as_mut() {
                *elapsed = elapsed.max(seconds);
            }
            true
        }
    }

    #[test]
    fn the_raw_playback_buffer_holds_at_most_twelve_frames_and_48_megabytes() {
        // A 2048 x 1024 RGB24 picture is 6 MB: eight fit.
        assert_eq!(raw_playback_buffer_capacity(2048 * 1024 * 3, 1000), 8);
        // Small pictures: twelve at most.
        assert_eq!(raw_playback_buffer_capacity(1000 * 500 * 3, 1000), 12);
        // Never more than the frames to play.
        assert_eq!(raw_playback_buffer_capacity(1000 * 500 * 3, 5), 5);
        // A 4096 x 2048 picture is 24 MB (two fit); the 8K picture has its own two buffers.
        assert_eq!(raw_playback_buffer_capacity(4096 * 2048 * 3, 1000), 2);
        assert_eq!(raw_playback_buffer_capacity(8192 * 4096 * 3, 1000), 0);
        assert_eq!(try_allocate_frame(12).map(|frame| frame.len()), Some(12));
    }

    /// A session that "renders" the number of the frame into every byte, in a set time.
    struct FakeSession {
        frame_seconds: f64,
        render: Duration,
        rendered: Vec<i64>,
        destinations: Vec<usize>,
        /// The look-ahead is lost once this frame was rendered.
        loses_lookahead_at: Option<i64>,
        fails_at: Option<i64>,
        discards: usize,
    }

    impl FakeSession {
        fn new(frame_seconds: f64, render_milliseconds: u64) -> FakeSession {
            FakeSession {
                frame_seconds,
                render: Duration::from_millis(render_milliseconds),
                rendered: Vec::new(),
                destinations: Vec::new(),
                loses_lookahead_at: None,
                fails_at: None,
                discards: 0,
            }
        }

        fn develop(&mut self, time: doublefish_core::TimeSpan, cancellation: &CancellationToken) -> Result<u8, AppError> {
            let index = (time.total_seconds() / self.frame_seconds).round() as i64;
            if !self.render.is_zero() {
                std::thread::sleep(self.render);
            }
            if cancellation.is_cancellation_requested() {
                return Err(cancelled());
            }
            if self.fails_at == Some(index) {
                return Err(AppError::message("The frame could not be developed."));
            }
            self.rendered.push(index);
            Ok(index as u8)
        }
    }

    impl LookaheadSession for FakeSession {
        fn render_into(
            &mut self,
            time: doublefish_core::TimeSpan,
            destination: &mut [u8],
            _predict: PredictNextPlaybackFrame<'_>,
            cancellation: &CancellationToken,
            _end_frame_exclusive: Option<i64>,
        ) -> Result<(), AppError> {
            let value = self.develop(time, cancellation)?;
            self.destinations.push(destination.as_ptr() as usize);
            destination.fill(value);
            Ok(())
        }

        fn has_two_frame_lookahead(&self) -> bool {
            self.loses_lookahead_at.is_none_or(|lost| self.rendered.last().is_none_or(|last| *last < lost))
        }

        fn discard_prefetch(&mut self) -> Result<(), AppError> {
            self.discards += 1;
            Ok(())
        }
    }

    /// Runs the buffer over frames 10..=last and returns what was shown: (frame, seconds on the clock).
    fn play_buffered(
        session: &mut FakeSession,
        last: i64,
        capacity: usize,
        spare: bool,
        clock: &impl PlaybackClock,
        cancellation: &CancellationToken,
    ) -> (Result<i64, AppError>, Vec<(i64, f64)>) {
        let first = 10;
        let mut shown: Vec<(i64, f64)> = Vec::new();
        let frame_seconds = session.frame_seconds;
        let outcome = {
            let mut present = |index: i64, pixels: &[u8]| -> Result<(), AppError> {
                assert!(pixels.iter().all(|byte| *byte == index as u8), "frame {index} carries another frame's picture");
                clock.start();
                shown.push((index, clock.elapsed().unwrap()));
                Ok(())
            };
            let first_pixels = vec![first as u8; 16];
            let native_spare = spare.then(|| vec![0_u8; 16]);
            present_buffered_raw_frames(session, (first, last), frame_seconds, first_pixels, capacity, clock, &mut present, cancellation, native_spare)
        };
        (outcome, shown)
    }

    #[test]
    fn a_fast_renderer_shows_every_frame_at_its_time() {
        let frame_seconds = 1.0 / 32.0;
        let mut session = FakeSession::new(frame_seconds, 0);
        let (outcome, shown) = play_buffered(&mut session, 40, 4, false, &ManualClock::default(), &CancellationToken::none());
        assert_eq!(outcome.unwrap(), 40);
        let expected = (10..=40).map(|frame| (frame, (frame - 10) as f64 * frame_seconds)).collect::<Vec<_>>();
        assert_eq!(shown, expected, "every frame, in order and at its deadline");
        assert_eq!(session.discards, 1, "the prefetch is discarded when the buffer is left");
    }

    #[test]
    fn a_slow_renderer_skips_to_the_frame_on_the_clock() {
        // 100 frames per second, 25 ms to render a frame.
        let mut session = FakeSession::new(0.01, 25);
        let (outcome, shown) = play_buffered(&mut session, 60, 3, false, &Clock::default(), &CancellationToken::none());
        assert_eq!(outcome.unwrap(), 60, "the last frame is always shown");
        let frames: Vec<i64> = shown.iter().map(|(frame, _)| *frame).collect();
        assert!(frames.windows(2).all(|pair| pair[0] < pair[1]), "never backwards: {frames:?}");
        assert_eq!(frames[0], 10);
        assert!(frames.len() < 40, "late frames are skipped, not queued: {frames:?}");
        for (frame, time) in &shown {
            assert!(*time >= (frame - 10) as f64 * 0.01 - 0.0005, "frame {frame} was shown before its time");
        }
    }

    #[test]
    fn the_two_native_buffers_alternate() {
        let mut session = FakeSession::new(1.0 / 32.0, 0);
        let (outcome, shown) = play_buffered(&mut session, 25, 2, true, &ManualClock::default(), &CancellationToken::none());
        assert_eq!(outcome.unwrap(), 25);
        assert_eq!(shown.iter().map(|(frame, _)| *frame).collect::<Vec<i64>>(), (10..=25).collect::<Vec<i64>>());
        assert_eq!(session.destinations.len(), 15);
        let slots = [session.destinations[0], session.destinations[1]];
        assert_ne!(slots[0], slots[1]);
        for (frame, destination) in session.destinations.iter().enumerate() {
            assert_eq!(*destination, slots[frame % slots.len()], "the renderer alternates between the two buffers");
        }
    }

    #[test]
    fn a_lost_look_ahead_hands_the_playback_back_after_the_frame_it_rendered() {
        let mut session = FakeSession::new(1.0 / 32.0, 0);
        session.loses_lookahead_at = Some(14);
        let (outcome, shown) = play_buffered(&mut session, 40, 4, false, &ManualClock::default(), &CancellationToken::none());
        assert_eq!(outcome.unwrap(), 14, "the caller continues after the last frame shown");
        assert_eq!(shown.iter().map(|(frame, _)| *frame).collect::<Vec<i64>>(), [10, 11, 12, 13, 14]);
    }

    #[test]
    fn a_failed_render_and_a_cancellation_end_the_buffer() {
        let mut session = FakeSession::new(1.0 / 32.0, 0);
        session.fails_at = Some(13);
        let (outcome, shown) = play_buffered(&mut session, 40, 4, false, &ManualClock::default(), &CancellationToken::none());
        assert_eq!(outcome.unwrap_err().message, "The frame could not be developed.");
        assert!(shown.iter().all(|(frame, _)| *frame < 13));

        let source = CancellationTokenSource::new();
        let token = source.token();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            source.cancel();
        });
        let mut session = FakeSession::new(0.02, 1);
        let started = Instant::now();
        let (outcome, shown) = play_buffered(&mut session, 2000, 4, false, &Clock::default(), &token);
        canceller.join().unwrap();
        assert!(outcome.unwrap_err().cancelled);
        assert!(started.elapsed() < Duration::from_secs(2), "the cancellation ends the playback at once");
        assert!(shown.len() < 20);
        assert_eq!(session.discards, 1);
    }

    #[test]
    fn the_clock_starts_once_and_waits_for_its_times() {
        let clock = Clock::default();
        let none = CancellationToken::none();
        assert_eq!(clock.elapsed(), None);
        assert!(clock.wait_until(5.0, &none), "a clock that does not run does not wait");
        clock.start();
        let started = clock.elapsed().unwrap();
        clock.start();
        assert!(clock.elapsed().unwrap() >= started);
        assert!(clock.wait_until(0.02, &none));
        assert!(clock.elapsed().unwrap() >= 0.02);
        let cancelled = CancellationTokenSource::new();
        cancelled.cancel();
        assert!(!clock.wait_until(60.0, &cancelled.token()));
    }
}
