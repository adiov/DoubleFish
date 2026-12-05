//! Stereo samples for the headset encoder. The desktop playback clock selects the
//! samples, including silence while paused. FFmpeg reads this private loopback input.

use std::io::{self, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::audio::HeadsetSamples;

pub const SAMPLE_RATE: u32 = 48_000;
const POLL: Duration = Duration::from_millis(5);
// FFmpeg may probe a full 32 KiB of PCM before it reads the next video frame.
const PROBE_FRAMES: usize = 4096;

#[derive(Clone, Default)]
pub struct HeadsetAudio {
    source: Arc<Mutex<Option<Arc<HeadsetSamples>>>>,
}

impl HeadsetAudio {
    pub(super) fn same_output(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source)
    }

    pub(super) fn set_source(&self, source: Option<Arc<HeadsetSamples>>) {
        *self.source.lock().unwrap() = source;
    }

    pub(super) fn picture_shown(&self, position: f64) {
        if let Some(source) = self.source.lock().unwrap().as_ref() {
            source.picture_shown(position);
        }
    }

    pub(super) fn fill(&self, samples: &mut [f32]) {
        let source = self.source.lock().unwrap().clone();
        if let Some(source) = source {
            source.read(samples);
        } else {
            samples.fill(0.0);
        }
    }

    pub fn open_input(&self) -> Result<AudioInput, String> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|error| error.to_string())?;
        listener.set_nonblocking(true).map_err(|error| error.to_string())?;
        let url = format!("tcp://{}", listener.local_addr().map_err(|error| error.to_string())?);
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let (send, receive) = mpsc::sync_channel(4);
        let worker = thread::Builder::new().name("headset PCM".into()).spawn(move || {
            while !stopping.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((socket, _)) => {
                        drop(listener);
                        let _ = write_pcm(socket, receive, &stopping);
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::park_timeout(POLL),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }).map_err(|error| format!("Could not start headset audio. {error}"))?;
        Ok(AudioInput { url, stop, worker, audio: self.clone(), send, clock: Mutex::new(SampleClock::default()) })
    }
}

/// One encoder attempt. Dropping it also stops a worker waiting for FFmpeg to connect.
pub struct AudioInput {
    url: String,
    stop: Arc<AtomicBool>,
    worker: JoinHandle<()>,
    audio: HeadsetAudio,
    send: SyncSender<Vec<u8>>,
    clock: Mutex<SampleClock>,
}

impl AudioInput {
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Submit the audio for one video frame, including fractional frame rates. Even
    /// when encoding slows down the audio and video tracks advance by the same duration.
    pub fn submit_frame(&self, fps_num: u32, fps_den: u32, finished: &AtomicBool) -> bool {
        let frames = self.clock.lock().unwrap().advance(fps_num, fps_den);
        if frames == 0 {
            return true;
        }
        let mut samples = vec![0.0; frames * 2];
        self.audio.fill(&mut samples);
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        while !finished.load(Ordering::Acquire) && !self.stop.load(Ordering::Acquire) {
            match self.send.try_send(bytes) {
                Ok(()) => return true,
                Err(TrySendError::Full(pending)) => {
                    bytes = pending;
                    thread::sleep(POLL);
                }
                Err(TrySendError::Disconnected(_)) => return false,
            }
        }
        false
    }
}

impl Drop for AudioInput {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.worker.thread().unpark();
    }
}

#[derive(Default)]
struct SampleClock {
    remainder: u64,
    primed: bool,
    advance_credit: usize,
}

impl SampleClock {
    fn advance(&mut self, numerator: u32, denominator: u32) -> usize {
        let scaled = u64::from(SAMPLE_RATE) * u64::from(denominator) + self.remainder;
        let frames = (scaled / u64::from(numerator)) as usize;
        self.remainder = scaled % u64::from(numerator);
        if !self.primed {
            self.primed = true;
            self.advance_credit = PROBE_FRAMES.saturating_sub(frames);
            return frames + self.advance_credit;
        }
        let paid = frames.min(self.advance_credit);
        self.advance_credit -= paid;
        frames - paid
    }
}

fn write_pcm(mut socket: TcpStream, receive: Receiver<Vec<u8>>, stop: &AtomicBool) -> io::Result<()> {
    socket.set_nonblocking(false)?;
    socket.set_nodelay(true)?;
    socket.set_write_timeout(Some(Duration::from_secs(2)))?;
    while !stop.load(Ordering::Acquire) {
        match receive.recv_timeout(Duration::from_millis(50)) {
            Ok(bytes) => socket.write_all(&bytes)?,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => continue,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sends_exact_rational_durations_including_the_startup_audio() {
        for (num, den) in [(15, 1), (30000, 1001), (60000, 1001)] {
            let mut clock = SampleClock::default();
            let first = clock.advance(num, den);
            assert_eq!(first, PROBE_FRAMES);
            let total = first + (1..num).map(|_| clock.advance(num, den)).sum::<usize>();
            assert_eq!(total, SAMPLE_RATE as usize * den as usize);
        }
    }
}
