//! The Mute box and volume slider of the playback controls.

use eframe::egui;

use crate::app::AppState;

pub fn volume_controls(ui: &mut egui::Ui, state: &mut AppState) {
    // `PlaybackMuteChanged` / `PlaybackVolumeChanged`, and the notice when the sound fails.
    crate::audio::update(state);
    ui.checkbox(&mut state.mute, "Mute");
    ui.spacing_mut().slider_width = 58.0;
    ui.add(egui::Slider::new(&mut state.volume, 0.0..=1.0).show_value(false)).on_hover_text("Preview volume");
}
