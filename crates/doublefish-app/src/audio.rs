//! Port of `src/DoubleFish.App/PreviewAudio.cs` and its use in `MainWindow.Playback.cs`
//! (`PlayAudioAsync`, `PlaybackAudioLevel`): the sound of the clip while the preview plays.
//!
//! The WPF app has FFmpeg write the clip's audio to a temporary WAV file and plays it with
//! `MediaPlayer` from the position of the picture clock. Here FFmpeg decodes the playing range to
//! a pipe, at the sample rate of the output device, and `cpal` (WASAPI on Windows, Core Audio on
//! macOS; no C code) plays it. The picture clock stays the master: the output callback takes the
//! samples that belong to the clock's time, drops samples when it is behind and waits when it is
//! ahead. The FFmpeg arguments are those of `PreviewAudio.ExtractAsync`, plus the range.

use std::collections::VecDeque;
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use doublefish_core::api::MediaInfo;
use doublefish_core::ffmpeg::{ffmpeg_installation, preview_renderer};

use crate::app::AppState;
use crate::headset_audio::{HeadsetAudio, SAMPLE_RATE};
use crate::playback::PlaybackRequest;

/// How far the sound may be from the picture clock before it is moved, in seconds.
const SYNC_TOLERANCE_SECONDS: f64 = 0.05;
/// How much decoded sound is kept ahead of the clock, in seconds.
const BUFFERED_SECONDS: usize = 4;

/// What the window, the decoder thread and the output callback share for one playback.
struct Shared {
    cancel: AtomicBool,
    /// `PlaybackAudioLevel` as the bits of an `f32`.
    level: AtomicU32,
    media: MediaInfo,
    range_end: f64,
    /// For headset sharing, limit how far audio may run beyond a stalled picture.
    max_picture_lead: f64,
    /// Seconds: where the decoded range starts in the clip.
    range_start: f64,
    /// When the picture clock started, and the seconds into the decoded range at that moment.
    clock: Mutex<Option<(Instant, f64)>>,
    clock_changed: Condvar,
    /// Decoded stereo samples (left, right, …) at the device's sample rate, from the front.
    buffer: Mutex<VecDeque<f32>>,
    /// Frames (one sample per channel) of the clip handed to the device, and their peak level.
    delivered_frames: AtomicU64,
    peak: AtomicU32,
    device: Mutex<String>,
    error: Mutex<Option<String>>,
}

impl Shared {
    fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn picture_shown(&self, position: f64, follow_frames: bool) {
        let mut clock = self.clock.lock().unwrap();
        if self.cancelled() {
            return;
        }
        let offset = (position - self.range_start).max(0.0);
        let first = clock.is_none();
        // Coalesced window events can arrive after newer headset frames. Only
        // advance a running headset clock. A seek creates a new Shared instance.
        if first || (follow_frames && clock.is_some_and(|(_, last)| offset > last)) {
            *clock = Some((Instant::now(), offset));
            if first {
                self.clock_changed.notify_all();
            }
        }
    }
}

/// `PreviewAudio`.
#[derive(Default)]
pub struct PreviewAudio {
    current: Option<Arc<Shared>>,
    /// The playback that ended last, for its counters.
    last: Option<Arc<Shared>>,
    headset: Option<HeadsetAudio>,
    last_picture: Option<(Instant, f64)>,
    primed: bool,
    pending_prime: Option<(String, f64, f64, Instant)>,
}

impl PreviewAudio {
    /// Starts decoding the range of `request` and opens the output device, silent until
    /// `start_clock`. Does nothing for a clip without sound.
    pub fn prepare(&mut self, request: &PlaybackRequest, level: f32) {
        if self.primed && self.matches(&request.media, request.start, request.end)
            && self.current.as_ref().is_some_and(|shared| shared.error.lock().unwrap().is_none()) {
            self.primed = false;
            self.set_level(level);
            return;
        }
        self.prepare_range(request.media.clone(), request.start, request.end, level, false);
    }

    fn matches(&self, media: &MediaInfo, start: f64, end: f64) -> bool {
        self.current.as_ref().is_some_and(|shared| {
            shared.media.path == media.path && shared.range_start == start && shared.range_end == end
        })
    }

    fn prime_if_settled(&mut self, media: &MediaInfo, start: f64, end: f64, level: f32) {
        if self.primed && self.matches(media, start, end) {
            return;
        }
        if self.primed {
            self.stop();
        }
        if self.headset.is_none() || !media.has_audio || end <= start {
            self.pending_prime = None;
            return;
        }
        match &self.pending_prime {
            Some((path, from, to, since)) if *path == media.path && *from == start && *to == end => {
                if since.elapsed() >= Duration::from_millis(200) {
                    self.prepare_range(media.clone(), start, end, level, false);
                    self.primed = true;
                }
            }
            _ => self.pending_prime = Some((media.path.clone(), start, end, Instant::now())),
        }
    }

    fn prepare_range(&mut self, media: MediaInfo, start: f64, end: f64, level: f32, running: bool) {
        self.stop();
        if !media.has_audio || end <= start {
            return;
        }
        let frame_rate = media.frame_rate_fps();
        let max_picture_lead = if self.headset.is_some() && frame_rate > 0.0 {
            (2.0 / frame_rate).max(0.1)
        } else if self.headset.is_some() {
            0.1
        } else {
            f64::INFINITY
        };
        let shared = Arc::new(Shared {
            cancel: AtomicBool::new(false),
            level: AtomicU32::new(level.to_bits()),
            media,
            range_start: start,
            range_end: end,
            max_picture_lead,
            clock: Mutex::new(running.then(|| (Instant::now(), 0.0))),
            clock_changed: Condvar::new(),
            buffer: Mutex::new(VecDeque::new()),
            delivered_frames: AtomicU64::new(0),
            peak: AtomicU32::new(0.0_f32.to_bits()),
            device: Mutex::new(String::new()),
            error: Mutex::new(None),
        });
        let remote = self.headset.as_ref().map(|headset| {
            let source = Arc::new(HeadsetSamples { shared: shared.clone(), cursor: Mutex::new(Cursor::default()) });
            headset.set_source(Some(source.clone()));
            source
        });
        self.current = Some(shared.clone());
        let spawned = std::thread::Builder::new().name("doublefish-audio".to_owned()).spawn(move || {
            let result = if let Some(remote) = remote {
                set(&shared.device, "Headset, 48000 Hz stereo".into());
                decode(&shared, SAMPLE_RATE, Some(&remote))
            } else {
                play(&shared)
            };
            if let Err(message) = result {
                if !shared.cancelled() {
                    set(&shared.error, Some(message));
                }
            }
        });
        if let (Err(error), Some(shared)) = (spawned, &self.current) {
            set(&shared.error, Some(format!("Could not start the audio thread: {error}")));
        }
    }

    /// Move a playing clip between the desktop device and the headset at its current
    /// picture-clock position. Changing the route during pre-roll keeps it silent.
    pub fn set_headset_output(&mut self, output: Option<HeadsetAudio>) {
        match (&self.headset, &output) {
            (None, None) => return,
            (Some(old), Some(new)) if old.same_output(new) => return,
            _ => {}
        }
        let resume = self.current.as_ref().filter(|_| !self.primed).map(|shared| {
            let picture = if self.headset.is_some() {
                shared.clock.lock().unwrap().map(|(shown, offset)| (shown, shared.range_start + offset))
            } else {
                self.last_picture
            };
            let position = picture.map_or(shared.range_start, |(shown, position)| {
                position + shown.elapsed().as_secs_f64().min(0.05)
            });
            (shared.media.clone(), position, shared.range_end, shared.level(), picture.is_some())
        });
        self.stop();
        self.headset = output;
        if let Some((media, position, end, level, running)) = resume {
            self.prepare_range(media, position, end, level, running);
            self.last_picture = running.then(|| (Instant::now(), position));
        }
    }

    /// The first frame is on screen at `position` seconds: the sound starts there.
    pub fn start_clock(&mut self, position: f64) {
        if let Some(shared) = &self.current {
            self.last_picture = Some((Instant::now(), position));
            shared.picture_shown(position, self.headset.is_some());
        }
    }

    /// `SetVolume`.
    pub fn set_level(&self, level: f32) {
        if let Some(shared) = &self.current {
            shared.level.store(level.to_bits(), Ordering::Relaxed);
        }
    }

    /// `Stop`.
    pub fn stop(&mut self) {
        self.primed = false;
        self.pending_prime = None;
        self.last_picture = None;
        if let Some(shared) = self.current.take() {
            shared.cancel.store(true, Ordering::Relaxed);
            set(&shared.clock, None);
            shared.clock_changed.notify_all();
            self.last = Some(shared);
        }
        if let Some(headset) = &self.headset {
            headset.set_source(None);
        }
    }

    /// Why the sound of the running playback failed, once.
    pub fn take_error(&self) -> Option<String> {
        self.current.as_ref().and_then(|shared| shared.error.lock().ok().and_then(|mut error| error.take()))
    }

    fn newest(&self) -> Option<&Arc<Shared>> {
        self.current.as_ref().or(self.last.as_ref())
    }

    /// Frames of the clip's sound handed to the output device in the newest playback.
    pub fn delivered_frames(&self) -> u64 {
        self.newest().map_or(0, |shared| shared.delivered_frames.load(Ordering::Relaxed))
    }

    /// The largest sample value handed to the device in the newest playback (1.0 is full scale).
    pub fn peak(&self) -> f32 {
        self.newest().map_or(0.0, |shared| f32::from_bits(shared.peak.load(Ordering::Relaxed)))
    }

    /// The output format of the newest playback, as text.
    pub fn device(&self) -> String {
        self.newest().and_then(|shared| shared.device.lock().ok().map(|device| device.clone())).unwrap_or_default()
    }
}

impl Drop for PreviewAudio {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set<T>(slot: &Mutex<T>, value: T) {
    if let Ok(mut slot) = slot.lock() {
        *slot = value;
    }
}

/// `PlaybackAudioLevel`.
pub fn playback_audio_level(state: &AppState) -> f32 {
    if state.mute { 0.0 } else { state.volume.clamp(0.0, 1.0) }
}

/// Play was pressed and the picture is being prepared (`TogglePlayback`).
pub fn playback_starting(state: &mut AppState, request: &PlaybackRequest) {
    let level = playback_audio_level(state);
    state.audio.prepare(request, level);
}

/// Prepare only the first half-second at a settled playhead. The decoder sleeps
/// until the first picture is presented, or until a seek or disconnect cancels it.
pub fn prime_headset_preview(state: &mut AppState) {
    if state.audio.headset.is_none() || state.is_playing() || state.is_opening() || !state.has_playback_controls() {
        return;
    }
    let level = playback_audio_level(state);
    if let Some(session) = &state.session {
        let (first, last, end) = session.playback_bounds();
        let start = if session.timeline < first || session.timeline >= last { first } else { session.timeline };
        state.audio.prime_if_settled(&session.clip.media, start, end, level);
    }
}

/// A frame of the playback is on screen; the first one starts the clock (`PlayAudioAsync`).
pub fn frame_shown(state: &mut AppState, position: f64) {
    state.audio.start_clock(position);
    update(state);
}

/// Called while the playback controls are drawn: the level, and `ShowPlaybackAudioError`.
pub fn update(state: &mut AppState) {
    state.audio.set_level(playback_audio_level(state));
    if state.is_playing() {
        if let Some(message) = state.audio.take_error() {
            state.status = "Playing · Audio unavailable".to_owned();
            state.status_tooltip = Some(message);
        }
    }
}

/// The arguments of `PreviewAudio.ExtractAsync` for the range, raw 32-bit float stereo to a pipe.
pub fn ffmpeg_arguments(media: &MediaInfo, is_cinema_raw: bool, start: f64, end: f64, sample_rate: u32) -> Vec<String> {
    let mut arguments: Vec<String> = ["-hide_banner", "-nostdin", "-loglevel", "error"].map(str::to_owned).to_vec();
    if start > 0.0 {
        arguments.extend(["-ss".to_owned(), format!("{start:.6}")]);
    }
    arguments.extend(["-i".to_owned(), media.path.clone()]);
    arguments.extend(["-t".to_owned(), format!("{:.6}", (end - start).max(0.0))]);
    arguments.extend(["-vn", "-sn", "-dn"].map(str::to_owned));
    if is_cinema_raw && media.audio_stream_count >= 2 && media.audio_stream_count == media.audio_channel_count {
        arguments.extend(
            [
                "-filter_complex",
                "[0:a:0][0:a:1]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR,aresample=async=1:first_pts=0[stereo]",
                "-map",
                "[stereo]",
            ]
            .map(str::to_owned),
        );
    } else {
        arguments.extend(["-map", "0:a:0", "-af", "aresample=async=1:first_pts=0"].map(str::to_owned));
    }
    arguments.extend(["-c:a", "pcm_f32le", "-ar"].map(str::to_owned));
    arguments.push(sample_rate.to_string());
    arguments.extend(["-ac", "2", "-f", "f32le", "pipe:1"].map(str::to_owned));
    arguments
}

/// What the output callback keeps between calls.
#[derive(Default)]
struct Cursor {
    /// Frames taken from the decoder's output so far (played or dropped).
    consumed: i64,
    aligned: bool,
}

/// One reader of the decoded PCM for the current headset playback. FFmpeg never
/// needs a Core Audio or WASAPI device for this route.
pub(super) struct HeadsetSamples {
    shared: Arc<Shared>,
    cursor: Mutex<Cursor>,
}

impl HeadsetSamples {
    pub(super) fn picture_shown(&self, position: f64) {
        self.shared.picture_shown(position, true);
    }

    pub(super) fn read(&self, out: &mut [f32]) {
        if self.shared.cancelled() {
            out.fill(0.0);
            return;
        }
        let mut cursor = self.cursor.lock().unwrap();
        fill(&self.shared, &mut cursor, SAMPLE_RATE, out.len() / 2, |frame, left, right| {
            out[frame * 2] = left;
            out[frame * 2 + 1] = right;
        });
    }
}

/// Fills one buffer of the device. `output(frame, left, right)` writes one frame.
fn fill(shared: &Shared, cursor: &mut Cursor, sample_rate: u32, frames: usize, mut output: impl FnMut(usize, f32, f32)) {
    let level = shared.level();
    let mut written = 0;
    let clock = shared.clock.lock().ok().and_then(|clock| *clock);
    if let (Some((started, offset)), Ok(mut buffer)) = (clock, shared.buffer.lock()) {
        // The frame the picture clock is at when this buffer starts.
        let elapsed = started.elapsed().as_secs_f64().min(shared.max_picture_lead);
        let target = ((elapsed + offset) * f64::from(sample_rate)) as i64;
        let tolerance = (SYNC_TOLERANCE_SECONDS * f64::from(sample_rate)) as i64;
        let behind = target - cursor.consumed;
        if behind > tolerance || (!cursor.aligned && behind > 0) {
            let dropped = (behind as usize).min(buffer.len() / 2);
            buffer.drain(..dropped * 2);
            cursor.consumed += dropped as i64;
        }
        cursor.aligned = true;
        if target - cursor.consumed >= -tolerance {
            let mut peak = f32::from_bits(shared.peak.load(Ordering::Relaxed));
            let limit = ((offset + shared.max_picture_lead) * f64::from(sample_rate)) as i64;
            let available = limit.saturating_sub(cursor.consumed).max(0) as usize;
            while written < frames.min(available) {
                let (Some(left), Some(right)) = (buffer.pop_front(), buffer.pop_front()) else { break };
                let (left, right) = (left * level, right * level);
                peak = peak.max(left.abs()).max(right.abs());
                output(written, left, right);
                written += 1;
            }
            cursor.consumed += written as i64;
            shared.delivered_frames.fetch_add(written as u64, Ordering::Relaxed);
            shared.peak.store(peak.to_bits(), Ordering::Relaxed);
        }
    }
    for frame in written..frames {
        output(frame, 0.0, 0.0);
    }
}

fn build_stream<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    shared: Arc<Shared>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let channels = usize::from(config.channels).max(1);
    let sample_rate = config.sample_rate;
    let mut cursor = Cursor { consumed: 0, aligned: false };
    let errors = shared.clone();
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let frames = data.len() / channels;
            fill(&shared, &mut cursor, sample_rate, frames, |frame, left, right| {
                let samples = &mut data[frame * channels..(frame + 1) * channels];
                if channels == 1 {
                    samples[0] = T::from_sample((left + right) * 0.5);
                } else {
                    samples[0] = T::from_sample(left);
                    samples[1] = T::from_sample(right);
                    for sample in &mut samples[2..] {
                        *sample = T::from_sample(0.0);
                    }
                }
            });
        },
        move |error| set(&errors.error, Some(error.to_string())),
        None,
    )
}

/// The audio thread: opens the device, decodes the range into the buffer, and keeps the stream
/// until the sound has been played or the playback stops.
fn play(shared: &Arc<Shared>) -> Result<(), String> {
    let device = cpal::default_host().default_output_device().ok_or("No audio output device is available.")?;
    let supported = device.default_output_config().map_err(|error| error.to_string())?;
    let config = supported.config();
    let sample_rate = config.sample_rate;
    set(&shared.device, format!("{sample_rate} Hz, {} channels, {:?}", config.channels, supported.sample_format()));
    let stream = match supported.sample_format() {
        cpal::SampleFormat::F32 => build_stream::<f32>(&device, &config, shared.clone()),
        cpal::SampleFormat::I16 => build_stream::<i16>(&device, &config, shared.clone()),
        cpal::SampleFormat::U16 => build_stream::<u16>(&device, &config, shared.clone()),
        cpal::SampleFormat::I32 => build_stream::<i32>(&device, &config, shared.clone()),
        other => return Err(format!("The audio output format {other:?} is not supported.")),
    }
    .map_err(|error| error.to_string())?;
    stream.play().map_err(|error| error.to_string())?;
    let result = decode(shared, sample_rate, None);
    drop(stream);
    result
}

fn decode(shared: &Shared, sample_rate: u32, remote: Option<&HeadsetSamples>) -> Result<(), String> {
    let (media, start, end) = (&shared.media, shared.range_start, shared.range_end);
    let tools = ffmpeg_installation::locate().map_err(|error| error.to_string())?;
    let mut command = Command::new(&tools.ffmpeg_path);
    command
        .args(ffmpeg_arguments(media, preview_renderer::is_cinema_raw(media), start, end, sample_rate))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = command.spawn().map_err(|_| "Could not start FFmpeg to prepare preview audio.".to_owned())?;
    let mut decoded = child.stdout.take().ok_or("Could not start FFmpeg to prepare preview audio.")?;
    let stderr = child.stderr.take();
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(mut stderr) = stderr {
            let _ = stderr.read_to_string(&mut text);
        }
        text
    });

    let limit = sample_rate as usize * 2 * BUFFERED_SECONDS;
    let mut bytes = vec![0_u8; 32 * 1024];
    let mut pending = 0;
    loop {
        if remote.is_some() && shared.buffer.lock().unwrap().len() >= sample_rate as usize {
            // A half-second of stereo samples is ready. FFmpeg blocks on its pipe
            // during a long pause; neither worker polls while waiting for Play.
            drop(shared.clock_changed.wait_while(shared.clock.lock().unwrap(), |clock| {
                clock.is_none() && !shared.cancelled()
            }).unwrap());
        }
        // Decoding runs ahead of the clock only so far; FFmpeg waits on the full pipe.
        while !shared.cancelled() && shared.buffer.lock().map_or(0, |buffer| buffer.len()) > limit {
            // While the receiver opens, keep its buffered audio near the playhead.
            if let Some(remote) = remote {
                remote.read(&mut []);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if shared.cancelled() {
            break;
        }
        let read = match decoded.read(&mut bytes[pending..]) {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        let available = pending + read;
        // Keep a partial stereo frame in staging so a callback never consumes a
        // lone left sample while its right sample is still being read.
        let whole = available - available % 8;
        if let Ok(mut buffer) = shared.buffer.lock() {
            buffer.extend(bytes[..whole].chunks_exact(4).map(|sample| f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]])));
        }
        bytes.copy_within(whole..available, 0);
        pending = available - whole;
    }
    drop(decoded);
    if shared.cancelled() {
        let _ = child.kill();
    }
    let status = child.wait();
    let error = errors.join().unwrap_or_default();
    if shared.cancelled() {
        return Ok(());
    }
    if !status.is_ok_and(|status| status.success()) {
        let error = error.trim();
        return Err(if error.is_empty() { "FFmpeg could not decode the audio track.".to_owned() } else { error.to_owned() });
    }
    if remote.is_some() {
        // The shared source owns the remaining clip samples. A paired headset
        // needs no local output stream kept alive after decoding reaches EOF.
        return Ok(());
    }

    // Keep the device open until the decoded sound has been played (`_endTimer`).
    let patience = Instant::now() + Duration::from_secs_f64((end - start).max(0.0) + BUFFERED_SECONDS as f64 + 60.0);
    while !shared.cancelled() && Instant::now() < patience && shared.buffer.lock().map_or(0, |buffer| buffer.len()) > 0 {
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// `--smoke-audio <clip>`: plays the clip through the window's own playback without a window and
/// reports how much of its sound reached the output device. Nobody listens in a check run, so
/// the frames handed to the device are counted.
pub fn smoke(clip_path: &str) -> Result<(), String> {
    let clip_path = std::path::absolute(clip_path).map_err(|error| error.to_string())?.to_string_lossy().into_owned();
    let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
    let wait = |state: &mut AppState, what: &str, seconds: u64, done: &dyn Fn(&AppState) -> bool| -> Result<(), String> {
        let started = Instant::now();
        loop {
            state.handle_events();
            state.tick();
            update(state);
            if done(state) {
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(seconds) {
                return Err(format!("Timed out while {what}. Status: {}", state.status));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    };

    state.load_clip(&clip_path);
    wait(&mut state, "opening the clip", 120, &|state| !state.is_opening())?;
    let media = state.session.as_ref().map(|session| session.clip.media.clone()).ok_or_else(|| format!("The clip did not open: {}", state.status))?;
    println!("opened: {} (audio: {}, {} Hz)", state.clip_details, media.has_audio, media.audio_sample_rate);
    wait(&mut state, "rendering the preview", 300, &|state| {
        state.status == "Preview ready" || state.preview_hint.as_deref() == Some("No preview available")
    })?;

    state.toggle_playback();
    if !state.is_playing() {
        return Err(format!("Playback did not start: {}", state.status));
    }
    let started = Instant::now();
    let mut statuses: Vec<String> = Vec::new();
    wait(&mut state, "playing", 300, &|state| !state.is_playing())?;
    statuses.push(state.status.clone());
    let seconds = started.elapsed().as_secs_f64();
    // The device keeps the callback running for a moment after the picture ends.
    std::thread::sleep(Duration::from_millis(200));
    let (frames, peak, device) = (state.audio.delivered_frames(), state.audio.peak(), state.audio.device());
    println!("playback: {} after {seconds:.2} s", statuses.join(" | "));
    println!("audio device: {device}");
    println!("audio frames delivered to the device: {frames} (peak {peak:.3}, volume {:.2})", playback_audio_level(&state));
    if let Some(tooltip) = &state.status_tooltip {
        println!("status details: {tooltip}");
    }
    if state.status != "Playback finished" {
        return Err(format!("Playback ended with: {}", state.status));
    }
    if frames == 0 {
        return Err("No audio reached the output device.".to_owned());
    }
    if peak <= 0.0 {
        return Err("Only silence reached the output device.".to_owned());
    }
    println!("smoke-audio: ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared(offset: f64, samples: impl IntoIterator<Item = f32>) -> Shared {
        Shared {
            cancel: AtomicBool::new(false),
            level: AtomicU32::new(0.5_f32.to_bits()),
            media: MediaInfo::default(),
            range_end: 1.0,
            max_picture_lead: f64::INFINITY,
            range_start: 0.0,
            clock: Mutex::new(Some((Instant::now(), offset))),
            clock_changed: Condvar::new(),
            buffer: Mutex::new(samples.into_iter().collect()),
            delivered_frames: AtomicU64::new(0),
            peak: AtomicU32::new(0.0_f32.to_bits()),
            device: Mutex::new(String::new()),
            error: Mutex::new(None),
        }
    }

    fn run(shared: &Shared, cursor: &mut Cursor, frames: usize) -> Vec<(f32, f32)> {
        let mut out = vec![(9.0, 9.0); frames];
        fill(shared, cursor, 1000, frames, |frame, left, right| out[frame] = (left, right));
        out
    }

    #[test]
    fn extraction_arguments_follow_the_clip() {
        let media = MediaInfo { path: "clip.mp4".into(), has_audio: true, audio_stream_count: 1, audio_channel_count: 2, ..MediaInfo::default() };
        let arguments = ffmpeg_arguments(&media, false, 1.5, 4.0, 48000).join(" ");
        assert_eq!(
            arguments,
            "-hide_banner -nostdin -loglevel error -ss 1.500000 -i clip.mp4 -t 2.500000 -vn -sn -dn \
             -map 0:a:0 -af aresample=async=1:first_pts=0 -c:a pcm_f32le -ar 48000 -ac 2 -f f32le pipe:1"
        );
        // Cinema RAW Light with one channel per stream: the first two streams become left and right.
        let raw = MediaInfo { path: "clip.crm".into(), has_audio: true, audio_stream_count: 4, audio_channel_count: 4, ..MediaInfo::default() };
        let arguments = ffmpeg_arguments(&raw, true, 0.0, 2.0, 44100);
        assert!(!arguments.contains(&"-ss".to_owned()));
        assert!(arguments.contains(&"[stereo]".to_owned()));
        assert!(arguments.iter().any(|argument| argument.starts_with("[0:a:0][0:a:1]join=inputs=2")));
        assert!(!arguments.contains(&"0:a:0".to_owned()));
    }

    #[test]
    fn silence_until_the_clock_starts() {
        let shared = shared(0.0, [0.5, -0.5, 0.25, 0.25]);
        *shared.clock.lock().unwrap() = None;
        let mut cursor = Cursor { consumed: 0, aligned: false };
        assert_eq!(run(&shared, &mut cursor, 2), [(0.0, 0.0), (0.0, 0.0)]);
        assert_eq!(shared.buffer.lock().unwrap().len(), 4, "nothing is taken before the first frame is shown");
        assert_eq!(shared.delivered_frames.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn coalesced_window_frames_cannot_rewind_the_headset_audio_clock() {
        let shared = Arc::new(shared(0.0, []));
        *shared.clock.lock().unwrap() = None;
        let headset = HeadsetAudio::default();
        headset.set_source(Some(Arc::new(HeadsetSamples { shared: shared.clone(), cursor: Mutex::default() })));
        let mut audio = PreviewAudio::default();
        audio.current = Some(shared.clone());
        audio.headset = Some(headset.clone());
        headset.picture_shown(0.24);
        let worker_clock = shared.clock.lock().unwrap().unwrap();
        assert_eq!(worker_clock.1, 0.24);
        audio.start_clock(0.08);
        audio.start_clock(0.24);
        assert_eq!(shared.clock.lock().unwrap().unwrap(), worker_clock);
        audio.stop();
        headset.picture_shown(0.28);
        assert!(shared.clock.lock().unwrap().is_none());
    }

    #[test]
    fn samples_follow_the_picture_clock() {
        // 1000 Hz; the clock starts 0.2 s into the decoded range: 200 frames are skipped first.
        let samples = (0..400).flat_map(|frame| [frame as f32, -(frame as f32)]);
        let shared = shared(0.2, samples);
        let mut cursor = Cursor { consumed: 0, aligned: false };
        let out = run(&shared, &mut cursor, 3);
        let first = out[0].0 / 0.5;
        assert!((200.0..=210.0).contains(&first), "starts at the clock's position, got {first}");
        assert_eq!(out[1], ((first + 1.0) * 0.5, -(first + 1.0) * 0.5), "the level scales both channels");
        assert_eq!(shared.delivered_frames.load(Ordering::Relaxed), 3);
        assert!(f32::from_bits(shared.peak.load(Ordering::Relaxed)) >= (first + 2.0) * 0.5);

        // Ahead of the clock by more than the tolerance: the device gets silence and nothing is taken.
        cursor.consumed += 500;
        let left = shared.buffer.lock().unwrap().len();
        assert_eq!(run(&shared, &mut cursor, 2), [(0.0, 0.0), (0.0, 0.0)]);
        assert_eq!(shared.buffer.lock().unwrap().len(), left);

        // The decoder has nothing ready: silence for the rest of the buffer.
        cursor.consumed -= 500;
        shared.buffer.lock().unwrap().truncate(2);
        let out = run(&shared, &mut cursor, 3);
        assert_ne!(out[0], (0.0, 0.0));
        assert_eq!(&out[1..], [(0.0, 0.0), (0.0, 0.0)]);
    }

    #[test]
    fn headset_audio_uses_the_playing_clip_without_an_output_device_and_stops_on_seek() {
        if ffmpeg_installation::try_locate().is_none() {
            eprintln!("headset audio sample check skipped: FFmpeg is unavailable");
            return;
        }
        // A two-second stereo WAV. The second half reverses both channels' signs
        // so an old decoder or a seek to the wrong sample is distinguishable.
        let path = std::env::temp_dir().join(format!("doublefish-headset-audio-{}.wav", std::process::id()));
        let len = SAMPLE_RATE * 2 * 4;
        let mut wav = Vec::with_capacity(len as usize + 44);
        wav.extend(b"RIFF");
        wav.extend((36 + len).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16_u32.to_le_bytes());
        wav.extend(1_u16.to_le_bytes());
        wav.extend(2_u16.to_le_bytes());
        wav.extend(SAMPLE_RATE.to_le_bytes());
        wav.extend((SAMPLE_RATE * 4).to_le_bytes());
        wav.extend(4_u16.to_le_bytes());
        wav.extend(16_u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend(len.to_le_bytes());
        for frame in 0..SAMPLE_RATE * 2 {
            let sign = if frame < SAMPLE_RATE { 1_i16 } else { -1_i16 };
            wav.extend((sign * 16384).to_le_bytes());
            wav.extend((sign * -8192).to_le_bytes());
        }
        std::fs::write(&path, wav).unwrap();
        let media = MediaInfo {
            path: path.to_string_lossy().into_owned(), has_audio: true, audio_stream_count: 1, audio_channel_count: 2,
            ..MediaInfo::default()
        };
        let headset = HeadsetAudio::default();
        let mut player = PreviewAudio::default();
        player.set_headset_output(Some(headset.clone()));
        let mut samples = [1.0; 128];
        let prime = |player: &mut PreviewAudio, start| {
            player.prime_if_settled(&media, start, 2.0, 0.5);
            assert!(player.current.is_none(), "moving the playhead does not open a decoder");
            player.pending_prime.as_mut().unwrap().3 -= Duration::from_secs(1);
            player.prime_if_settled(&media, start, 2.0, 0.5);
            let shared = player.current.as_ref().unwrap();
            let until = Instant::now() + Duration::from_secs(8);
            while shared.buffer.lock().unwrap().len() < SAMPLE_RATE as usize {
                assert!(player.take_error().is_none() && Instant::now() < until, "decoder failed to supply audio");
                std::thread::sleep(Duration::from_millis(5));
            }
            let count = shared.buffer.lock().unwrap().len();
            assert!(count <= SAMPLE_RATE as usize + 8192, "only half a second and one decoder read may be prepared");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(shared.buffer.lock().unwrap().len(), count, "the paused decoder is asleep");
            Arc::downgrade(shared)
        };
        let old = prime(&mut player, 0.25);
        let other = MediaInfo { path: "other-clip.wav".into(), ..media.clone() };
        player.prime_if_settled(&other, 0.0, 2.0, 0.5);
        assert!(player.current.is_none() && old.upgrade().unwrap().cancelled());
        for (start, sign) in [(0.0, 1.0), (1.25, -1.0)] {
            let primed = prime(&mut player, start);
            let request = PlaybackRequest {
                media: media.clone(), start, end: 2.0, width: 1920, last: 1.96, frame_seconds: 0.04,
                source: crate::playback::PlaybackSource::Source {
                    lens: None, color: doublefish_core::api::ColorTransform::none(), native_fisheye: false,
                },
            };
            player.prepare(&request, 0.5);
            assert!(Arc::ptr_eq(&primed.upgrade().unwrap(), player.current.as_ref().unwrap()));
            headset.fill(&mut samples);
            assert_eq!(samples, [0.0; 128], "audio waits for the first image");
            player.start_clock(start);
            headset.fill(&mut samples);
            for pair in samples.chunks_exact(2) {
                assert!((pair[0] - sign * 0.25).abs() < 0.001 && (pair[1] + sign * 0.125).abs() < 0.001);
            }
            player.set_level(0.0);
            headset.fill(&mut samples);
            assert_eq!(samples, [0.0; 128], "mute takes effect in the same receiver");
            player.stop();
            headset.fill(&mut samples);
            assert_eq!(samples, [0.0; 128], "paused or seeking");
            let until = Instant::now() + Duration::from_secs(4);
            while primed.strong_count() > 1 {
                assert!(Instant::now() < until, "the decoder thread should exit on stop");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn play_keeps_the_primed_headset_decoder_until_the_picture_clock_starts() {
        let Some(tools) = ffmpeg_installation::try_locate() else {
            eprintln!("headset playback check skipped: FFmpeg is unavailable");
            return;
        };
        let folder = crate::clip_edits::tests::test_folder("headset-play");
        let path = folder.join("clip.mp4");
        let made = Command::new(tools.ffmpeg_path).args([
            "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x160:r=25",
            "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=48000", "-t", "1.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-ac", "2", "-y",
        ]).arg(&path).output().unwrap();
        assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        let (mut session, export) = crate::clip_edits::tests::session_for(&path);
        session.clip.media.has_audio = true;
        session.clip.media.width = 320;
        session.clip.media.height = 160;
        session.clip.media.duration = doublefish_core::TimeSpan::from_seconds(1.2);
        session.clip.media.reported_video_frame_count = Some(30);
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        state.view.show_source = true;
        let headset = HeadsetAudio::default();
        state.audio.set_headset_output(Some(headset.clone()));
        prime_headset_preview(&mut state);
        state.audio.pending_prime.as_mut().unwrap().3 -= Duration::from_secs(1);
        prime_headset_preview(&mut state);
        let primed = Arc::downgrade(state.audio.current.as_ref().unwrap());
        let until = Instant::now() + Duration::from_secs(20);
        while primed.upgrade().unwrap().buffer.lock().unwrap().len() < SAMPLE_RATE as usize {
            assert!(Instant::now() < until, "decoder did not prime");
            std::thread::sleep(Duration::from_millis(5));
        }
        state.toggle_playback();
        assert!(state.is_playing() && Arc::ptr_eq(&primed.upgrade().unwrap(), state.audio.current.as_ref().unwrap()));
        let mut heard = false;
        while state.is_playing() {
            state.handle_events();
            state.tick();
            let mut chunk = [0.0; 480];
            headset.fill(&mut chunk);
            heard |= chunk.iter().any(|sample| sample.abs() > 0.005);
            assert!(Instant::now() < until, "{}", state.status);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(heard && state.status == "Playback finished", "{}", state.status);
        while primed.strong_count() > 1 {
            assert!(Instant::now() < until, "decoder did not close the clip");
            std::thread::sleep(Duration::from_millis(5));
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(folder).unwrap();
    }

    #[test]
    fn mute_is_level_zero() {
        let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
        assert_eq!(playback_audio_level(&state), 0.8);
        state.mute = true;
        assert_eq!(playback_audio_level(&state), 0.0);
    }
}
