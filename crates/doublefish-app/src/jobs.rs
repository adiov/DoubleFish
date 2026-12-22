//! Background work: worker threads that report to the window through one channel. The UI thread
//! never waits for the engine; it drains the channel at the start of each frame.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use doublefish_core::api::{EyeCircle, EyeCircles, ExportProgress};

use crate::clip::OpenedClip;
use crate::export_queue::JobOutcome;
use crate::playback::PlaybackEvent;
use crate::preview::{AppError, DisplayPicture};

/// What `CircleDetector` found.
#[derive(Clone, Debug)]
pub enum DetectedCircles {
    Single(EyeCircle),
    Pair(EyeCircles),
}

/// Everything a worker thread can tell the window. `generation` values let the window drop the
/// result of work it has since replaced.
pub enum AppEvent {
    UpdateAvailable(crate::updates::Release),
    FFmpegSetup(crate::ffmpeg_setup::Event),
    ResolvePluginFinished(Result<String, String>),
    ClipOpened { generation: u64, path: String, result: Result<Box<OpenedClip>, AppError> },
    Preview { generation: u64, spherical: bool, result: Result<DisplayPicture, AppError> },
    Playback { generation: u64, spherical: bool, event: PlaybackEvent },
    PlaybackFrame { generation: u64, spherical: bool, latest: Arc<Mutex<Option<PlaybackEvent>>> },
    ExportProgress { id: u64, progress: ExportProgress },
    ExportFinished { id: u64, outcome: JobOutcome },
    CirclesDetected { generation: u64, result: Result<DetectedCircles, AppError> },
    Library(crate::library::LibraryEvent),
    Corrections(crate::corrections::CorrectionsEvent),
    Stereo(crate::stereo::StereoEvent),
    Raw(crate::raw_development::RawEvent),
    Batch(crate::batch::BatchEvent),
    Desktop(crate::desktop_mcp::Request),
}

/// The sending end handed to worker threads.
#[derive(Clone)]
pub struct Emitter {
    sender: Sender<AppEvent>,
    ctx: Option<eframe::egui::Context>,
    pub headset: crate::headset::HeadsetPlayback,
}

impl Emitter {
    /// The client disconnected. Ask the window to close using its usual save and export checks.
    pub fn request_window_close(&self) {
        if let Some(ctx) = &self.ctx {
            ctx.send_viewport_cmd(eframe::egui::ViewportCommand::Close);
            ctx.request_repaint();
        }
    }

    /// Keep a single pending picture per playback. A terminal event follows its final picture
    /// through the same channel, even if the window did not repaint between the two.
    pub fn playback(&self, generation: u64, spherical: bool) -> impl FnMut(PlaybackEvent) + Send + '_ {
        let latest = Arc::new(Mutex::new(None));
        move |event| {
            if let PlaybackEvent::Frame { position, picture } = &event {
                if spherical {
                    self.headset.publish(generation, *position, picture);
                }
                let replaced = latest.lock().unwrap_or_else(std::sync::PoisonError::into_inner).replace(event);
                if replaced.is_none() {
                    self.emit(AppEvent::PlaybackFrame { generation, spherical, latest: latest.clone() });
                }
            } else {
                self.emit(AppEvent::Playback { generation, spherical, event });
            }
        }
    }

    /// Queues an event and wakes the window.
    pub fn emit(&self, event: AppEvent) {
        if self.sender.send(event).is_ok() {
            if let Some(ctx) = &self.ctx {
                ctx.request_repaint();
            }
        }
    }

    /// Runs `work` on a new thread. The engine's own parallel work uses rayon; this thread only
    /// drives one job, with a stack large enough for the developer's recursion-free but array-heavy frames.
    pub fn spawn(&self, name: &str, work: impl FnOnce(Emitter) + Send + 'static) {
        let emitter = self.clone();
        let spawned = std::thread::Builder::new()
            .name(format!("doublefish-{name}"))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || work(emitter));
        if let Err(error) = spawned {
            eprintln!("DoubleFish: could not start the {name} thread: {error}");
        }
    }
}

pub struct Jobs {
    pub emitter: Emitter,
    receiver: Receiver<AppEvent>,
}

impl Jobs {
    /// `ctx` is the window to wake when an event arrives; `None` without a window.
    pub fn new(ctx: Option<eframe::egui::Context>) -> Jobs {
        let (sender, receiver) = channel();
        Jobs { emitter: Emitter { sender, ctx, headset: Default::default() }, receiver }
    }

    /// The events that arrived since the last call.
    pub fn drain(&self) -> Vec<AppEvent> {
        self.receiver.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_window_keeps_one_notice_and_the_latest_frame_before_finish() {
        let jobs = Jobs::new(None);
        let mut emit = jobs.emitter.playback(7, true);
        for index in 0..30 {
            let picture = eframe::egui::ColorImage::from_rgb([1, 1], &[index; 3]).into();
            emit(PlaybackEvent::Frame { position: f64::from(index), picture });
        }
        emit(PlaybackEvent::Finished);
        let events = jobs.drain();
        let [AppEvent::PlaybackFrame { generation: 7, latest, .. },
            AppEvent::Playback { generation: 7, event: PlaybackEvent::Finished, .. }] = events.as_slice() else {
            panic!("expected one frame notice followed by the terminal event");
        };
        let Some(PlaybackEvent::Frame { position, picture }) = latest.lock().unwrap().take() else {
            panic!("expected a completed picture");
        };
        assert_eq!(position, 29.0);
        assert_eq!(picture.pixels[0].to_array(), [29, 29, 29, 255]);
    }
}
