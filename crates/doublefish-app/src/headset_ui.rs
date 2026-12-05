use std::path::Path;
use std::time::{Duration, Instant};

use eframe::egui;

use super::{combo, muted, DoubleFishApp, ACCENT, NOTICE_TEXT, PANEL};
use crate::headset::{HeadsetPreview, HeadsetStatus};
use crate::headset_encoder::EncoderConfig;

/// Playback frames handed to the headset encoder per second.
#[derive(Default)]
pub(super) struct PlaybackRate {
    sample: Option<(Instant, u64)>,
    fps: Option<f64>,
}

impl PlaybackRate {
    fn update(&mut self, frames: Option<u64>) {
        let Some(frames) = frames else {
            *self = Self::default();
            return;
        };
        let now = Instant::now();
        let (start, first) = *self.sample.get_or_insert((now, frames));
        let seconds = (now - start).as_secs_f64();
        if seconds >= 1.0 {
            self.fps = Some(frames.saturating_sub(first) as f64 / seconds);
            self.sample = Some((now, frames));
        }
    }
}

impl DoubleFishApp {
    fn headset_source_available(&self) -> bool {
        self.state.editor_enabled() && matches!(crate::lookaround::spherical_layout(&self.state), Some((true, _)))
    }

    pub(super) fn update_headset(&mut self, ctx: &egui::Context) {
        let settings = self.state.preferences.headset;
        let mut render_width = None;
        let mut audio = None;
        let mut publisher = None;
        let mut input_frames = None;
        if let Some(headset) = &self.headset {
            let media = self.state.session.as_ref().filter(|_| self.headset_source_available()).map(|s| &s.clip.media);
            let config = EncoderConfig {
                width: settings.width as usize,
                frame_rate: settings.frame_rate(media.map(|m| m.frame_rate).unwrap_or_default()),
            };
            let with_audio = settings.audio && media.is_some_and(|m| m.has_audio);
            headset.configure(media.map(|m| Path::new(&m.path)), config, with_audio);
            let status = headset.status();
            if status.viewer.is_some() && media.is_some() {
                render_width = Some(settings.width);
                audio = with_audio.then(|| headset.audio().clone());
                input_frames = Some(status.input_frames);
                publisher = headset.publisher();
            }
            if publisher.is_none() || !self.state.is_playing() {
                let picture = self.state.picture.as_ref().filter(|_| media.is_some() && self.state.picture_is_spherical);
                headset.publish(picture.cloned());
            }
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        let resize = self.state.view.headset_width != render_width;
        let restart = resize && self.state.is_playing();
        if restart {
            // Restart from the displayed playhead at the requested render size.
            self.state.stop_playback();
        }
        self.state.jobs.emitter.headset.set_publisher(publisher);
        self.state.audio.set_headset_output(audio);
        if resize {
            self.state.view.headset_width = render_width;
            if restart {
                self.state.toggle_playback();
            } else {
                self.state.schedule_preview();
            }
        }
        crate::audio::prime_headset_preview(&mut self.state);
        self.headset_rate.update(input_frames.filter(|_| self.state.is_playing()));
    }

    pub(super) fn headset_status(&mut self, ui: &mut egui::Ui) {
        let Some(headset) = &self.headset else { return };
        let status = headset.status();
        let stop = ui.horizontal_wrapped(|ui| {
            ui.colored_label(ACCENT, "Headset preview");
            let stop = ui.button("Stop sharing").clicked();
            let connection = ui.label(connection_label(&status, self.headset_source_available()));
            if let Some(encoder) = status.encoder.as_deref() {
                connection.on_hover_text(encoder);
            }
            if let Some(fps) = self.headset_rate.fps {
                ui.weak(format!("{fps:.1} fps from editor"));
            }
            address(ui, headset.url());
            stop
        }).inner;
        if let Some(error) = status.error {
            ui.colored_label(NOTICE_TEXT, error);
        }
        if stop {
            self.headset = None;
        }
    }

    pub(super) fn headset_controls(&mut self, ui: &mut egui::Ui) {
        let available = self.headset_source_available();
        egui::Frame::new().fill(PANEL).corner_radius(6).inner_margin(8).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let settings = &mut self.state.preferences.headset;
            let previous = *settings;
            ui.horizontal_wrapped(|ui| {
                ui.strong("Video");
                ui.vertical(|ui| {
                    ui.set_width(120.0);
                    muted(ui, "Resolution per eye");
                    combo(ui, "headset_resolution", &mut settings.width, &[
                        ("960 × 960", 1920), ("1440 × 1440", 2880), ("1920 × 1920", 3840),
                    ]);
                });
                ui.vertical(|ui| {
                    ui.set_width(128.0);
                    muted(ui, "Frame rate");
                    combo(ui, "headset_frame_rate", &mut settings.max_fps, &[("Up to 30 fps", 30), ("Up to 60 fps", 60)]);
                });
            });
            ui.horizontal_wrapped(|ui| {
                ui.strong("Audio");
                ui.checkbox(&mut settings.audio, "Play clip audio on the headset")
                    .on_hover_text("Uses the editor’s preview volume and mute while a headset is watching.");
            });
            if *settings != previous {
                self.state.save_preferences();
            }
            if self.headset.is_none() {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(available, egui::Button::new("Start sharing")).clicked() {
                        self.headset_start_error = None;
                        match HeadsetPreview::start() {
                            Ok(headset) => self.headset = Some(headset),
                            Err(error) => self.headset_start_error = Some(error),
                        }
                    }
                    let help = if available {
                        "Open the sharing address in your headset browser on the same network."
                    } else {
                        "Select Projected with a stereo VR clip or photo."
                    };
                    ui.weak(help);
                });
                if let Some(error) = &self.headset_start_error {
                    ui.colored_label(NOTICE_TEXT, error);
                }
            }
        });
    }
}

fn address(ui: &mut egui::Ui, url: &str) {
    ui.monospace(url);
    if ui.button("Copy address").clicked() {
        ui.ctx().copy_text(url.to_owned());
    }
}

fn connection_label(status: &HeadsetStatus, available: bool) -> String {
    if let Some(viewer) = status.viewer {
        format!("Connected to {viewer}")
    } else if available {
        "Waiting for headset".into()
    } else {
        "Waiting for projected stereo media".into()
    }
}
