//! The "Stereo alignment" and "Image stabilization" sections of the Correction tab
//! (`AutomaticParallaxPanel` and `StabilizationPanel` in `MainWindow.xaml`).

use eframe::egui::{self, Align, ComboBox, Layout, RichText};

use crate::app::AppState;
use crate::corrections::{self, DETECTION_MODES, STABILIZATION_MODES};
use crate::ui::MUTED;

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(16.0).strong());
}

fn status_line(ui: &mut egui::Ui, text: &str) {
    if !text.is_empty() {
        ui.add(egui::Label::new(RichText::new(text).color(MUTED)).wrap());
    }
}

/// A drop-down over `(label, value)` pairs that fills the row. The new value when one was picked.
fn picker<T: PartialEq + Copy>(ui: &mut egui::Ui, id: &str, value: T, options: &[(&str, T)]) -> Option<T> {
    let selected = options.iter().find(|(_, option)| *option == value).map_or("", |(label, _)| *label);
    let mut picked = None;
    ComboBox::from_id_salt(id).selected_text(selected).width(ui.available_width()).show_ui(ui, |ui| {
        for (label, option) in options {
            if ui.selectable_label(*option == value, *label).clicked() && *option != value {
                picked = Some(*option);
            }
        }
    });
    picked
}

pub fn parallax_section(ui: &mut egui::Ui, state: &mut AppState) {
    let Some(session) = &state.session else { return };
    if session.defaults.is_none() || session.is_single_fisheye() {
        return;
    }
    let can_analyze = corrections::can_analyze_parallax(session);
    let analyzing = state.corrections.is_analyzing_parallax();
    let has_alignment = state.corrections.parallax_lens().is_some();
    let mut apply = state.corrections.apply_automatic_parallax;

    ui.add_space(12.0);
    heading(ui, "Stereo alignment");
    let analyze = ui
        .add_enabled(can_analyze && !analyzing, egui::Button::new("Analyze alignment"))
        .on_hover_text("Find corresponding details in both eyes of the clip")
        .clicked();
    status_line(ui, &state.corrections.parallax_status);
    if can_analyze && !analyzing && state.corrections.automatic_parallax.is_some() {
        if ui.button("Inspect matched details…").clicked() {
            corrections::inspect_parallax(state);
        }
        state.corrections.inspector.show(ui);
    } else if state.corrections.saved_parallax.is_some() && state.corrections.automatic_parallax.is_none() && !analyzing {
        status_line(ui, "The alignment sidecar contains lens corrections only. It has no recorded matches to inspect.");
    }

    if ui.add_enabled(can_analyze && has_alignment, egui::Checkbox::new(&mut apply, "Apply alignment")).changed() {
        corrections::set_apply_parallax(state, apply);
    }
    if analyze {
        corrections::analyze_parallax(state);
    }
}

pub fn stabilization_section(ui: &mut egui::Ui, state: &mut AppState) {
    let Some(session) = &state.session else { return };
    if session.clip.media.is_still_image {
        return;
    }
    let enabled = state.corrections.stabilization_picker_enabled;
    let mut strength = None;
    let mut detection = None;
    let mut cancel = false;

    ui.add_space(12.0);
    ui.separator();
    ui.add_space(6.0);
    heading(ui, "Image stabilization");
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if state.corrections.has_visible_stabilization() {
                cancel = ui.button("Cancel").clicked();
            }
            ui.add_enabled_ui(enabled, |ui| {
                strength = picker(ui, "stabilization_strength", state.corrections.strength, &STABILIZATION_MODES);
            });
        });
    });
    if state.corrections.has_recorded_motion && enabled {
        detection = picker(ui, "stabilization_detection", state.corrections.detection, &DETECTION_MODES);
    }
    status_line(ui, &state.corrections.stabilization_status);

    if cancel {
        corrections::cancel_stabilization(state);
    } else if strength.is_some() || detection.is_some() {
        let strength = strength.unwrap_or(state.corrections.strength);
        let detection = detection.unwrap_or(state.corrections.detection);
        if let Err(message) = corrections::set_stabilization(state, strength, detection) {
            state.corrections.stabilization_status = message;
        }
    }
}
