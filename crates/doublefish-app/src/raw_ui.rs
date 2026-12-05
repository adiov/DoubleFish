//! The RAW Dev tab and the "RAW processing scale" picker (`RawDevelopmentPanel.xaml`, and the
//! `RawPreviewScaleFields` and the click on `PreviewFrame` of `MainWindow.xaml`). The behaviour is
//! in `raw_development.rs`; this file draws the panel and forwards what the user did.

use eframe::egui::{self, Align, ComboBox, Layout, RichText, Sense, TextEdit};

use doublefish_core::api::CinemaRawPreviewScale;

use crate::app::AppState;
use crate::raw_development::{
    self, NumberField, RawField, RawPanel, WhiteBalanceSelection, BACKEND_MESSAGE, COLOUR_SPACES, ISO_TIP, UNAVAILABLE,
};
use crate::ui::MUTED;

/// `RawPreviewScales`.
const RAW_PREVIEW_SCALES: [(&str, CinemaRawPreviewScale); 3] =
    [("Full", CinemaRawPreviewScale::Full), ("Half", CinemaRawPreviewScale::Half), ("Quarter", CinemaRawPreviewScale::Quarter)];

fn is_raw(state: &AppState) -> bool {
    state.session.as_ref().is_some_and(|session| session.clip.is_cinema_raw)
}

/// `SectionHeading`.
fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(16.0).strong());
}

/// `FieldLabel`.
fn field_label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(3.0);
    ui.label(RichText::new(text).color(MUTED));
}

/// A drop-down over `(label, value)` pairs that fills the width. `tip` shows for the enabled and
/// the disabled picker. Returns the entry the user chose.
fn combo<T: PartialEq + Copy, L: AsRef<str>>(
    ui: &mut egui::Ui,
    id: &str,
    value: T,
    options: &[(L, T)],
    enabled: bool,
    tip: Option<&str>,
) -> Option<T> {
    let selected = options.iter().find(|(_, option)| *option == value).map_or("", |(label, _)| label.as_ref());
    let mut chosen = None;
    ui.add_enabled_ui(enabled, |ui| {
        let response = ComboBox::from_id_salt(id)
            .selected_text(selected)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for (label, option) in options {
                    if ui.selectable_label(*option == value, label.as_ref()).clicked() && *option != value {
                        chosen = Some(*option);
                    }
                }
            })
            .response;
        if let Some(tip) = tip {
            response.on_hover_text(tip).on_disabled_hover_text(tip);
        }
    });
    chosen
}

/// A check box of `Setup`: disabled with the "Unavailable" tooltip when the decoder lacks it.
fn check_box(ui: &mut egui::Ui, value: &mut bool, text: &str, available: bool) -> bool {
    ui.add_enabled(available, egui::Checkbox::new(value, text)).on_disabled_hover_text(UNAVAILABLE).changed()
}

/// A "Reset" button.
fn reset_button(ui: &mut egui::Ui, available: bool) -> bool {
    ui.add_enabled(available, egui::Button::new("Reset")).on_disabled_hover_text(UNAVAILABLE).clicked()
}

/// The text box of a number; true when it lost the keyboard after an edit.
fn number_text(ui: &mut egui::Ui, field: &mut NumberField, available: bool) -> bool {
    let response = ui
        .add_enabled(available, TextEdit::singleline(&mut field.text).desired_width(f32::INFINITY))
        .on_disabled_hover_text(UNAVAILABLE);
    let id = response.id.with("edited");
    if response.changed() {
        ui.data_mut(|data| data.insert_temp(id, true));
    }
    if response.lost_focus() && ui.data_mut(|data| data.remove_temp::<bool>(id)).unwrap_or(false) {
        field.text_committed();
        return true;
    }
    false
}

/// The slider of a number, snapping to its ticks; true when it was moved.
fn number_slider(ui: &mut egui::Ui, field: &mut NumberField, available: bool) -> bool {
    ui.spacing_mut().slider_width = ui.available_width();
    let slider = egui::Slider::new(&mut field.slider, field.minimum..=field.maximum).step_by(field.tick).show_value(false);
    let changed = ui.add_enabled(available, slider).on_disabled_hover_text(UNAVAILABLE).changed();
    if changed {
        field.slider_changed();
    }
    changed
}

/// A label, the text box and the slider under each other.
fn number_column(ui: &mut egui::Ui, label: &str, field: &mut NumberField, available: bool) -> bool {
    field_label(ui, label);
    let committed = number_text(ui, field, available);
    let moved = number_slider(ui, field, available);
    committed || moved
}

/// A row with a button docked right and the rest of the width for `left`.
fn docked_right<R>(
    ui: &mut egui::Ui,
    right: impl FnOnce(&mut egui::Ui) -> R,
    left: impl FnOnce(&mut egui::Ui),
) -> R {
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let result = right(ui);
            ui.with_layout(Layout::left_to_right(Align::Center), left);
            result
        })
        .inner
    })
    .inner
}

/// The "RAW processing scale" picker beside "Preview width"; shown for a CRM clip and enabled
/// for Quick development.
pub fn preview_scale(ui: &mut egui::Ui, state: &mut AppState) {
    raw_development::sync(state);
    if !is_raw(state) {
        return;
    }
    let enabled = state.raw.panel.is_quick_development_selected();
    ui.vertical(|ui| {
        ui.label(RichText::new("RAW processing scale").color(MUTED));
        ui.scope(|ui| {
            ui.set_width(110.0);
            let tip = "Choose the processing resolution for Quick development";
            if let Some(scale) = combo(ui, "raw_preview_scale", state.view.raw_scale, &RAW_PREVIEW_SCALES, enabled, Some(tip)) {
                state.view.raw_scale = scale;
                raw_development::preview_scale_changed(state);
            }
        });
    });
}

/// What the user did in the panel during one frame.
#[derive(Default)]
struct PanelActions {
    edited: bool,
    white_sample_requested: bool,
}

/// The RAW Dev tab.
pub fn raw_tab(ui: &mut egui::Ui, state: &mut AppState) {
    raw_development::sync(state);
    if !is_raw(state) {
        return;
    }
    let actions = panel(ui, &mut state.raw.panel);
    if actions.edited {
        raw_development::settings_changed(state);
    }
    if actions.white_sample_requested {
        raw_development::choose_raw_white(state);
    }
}

fn panel(ui: &mut egui::Ui, panel: &mut RawPanel) -> PanelActions {
    let mut actions = PanelActions::default();
    let capabilities = panel.capabilities;

    actions.edited |= check_box(ui, &mut panel.quick_development, "Quick development for preview", capabilities.quick_development);
    if !capabilities.available {
        ui.add(egui::Label::new(RichText::new(BACKEND_MESSAGE).color(MUTED)).wrap());
    }

    ui.add_space(8.0);
    heading(ui, "Lens correction");
    actions.edited |= check_box(ui, &mut panel.chromatic_aberration, "Chromatic aberration", capabilities.chromatic_aberration);
    actions.edited |=
        check_box(ui, &mut panel.peripheral_illumination, "Peripheral illumination", capabilities.peripheral_illumination);

    ui.add_space(8.0);
    field_label(ui, "Colour space");
    if let Some(color_space) = combo(ui, "raw_colour_space", panel.color_space, &COLOUR_SPACES, true, None) {
        panel.select_colour_space(color_space);
        actions.edited = true;
    }
    field_label(ui, "Gamma");
    if let Some(gamma) = combo(ui, "raw_gamma", panel.gamma, &panel.gamma_choices(), true, None) {
        panel.gamma = gamma;
        actions.edited = true;
    }

    // White balance.
    if docked_right(ui, |ui| reset_button(ui, true), |ui| field_label(ui, "White balance")) {
        panel.reset_field(RawField::WhiteBalance);
        actions.edited = true;
    }
    let modes = panel.white_balance_modes();
    let mut chosen = None;
    let pick_white = docked_right(
        ui,
        |ui| {
            ui.add_enabled(capabilities.click_white_balance, egui::Button::new("Pick white"))
                .on_disabled_hover_text(UNAVAILABLE)
                .clicked()
        },
        |ui| chosen = combo(ui, "raw_white_balance", panel.white_balance, &modes, true, None),
    );
    match chosen.map(|mode| panel.select_white_balance(mode)) {
        Some(WhiteBalanceSelection::Edited) => actions.edited = true,
        Some(WhiteBalanceSelection::WhiteSampleRequested) => actions.white_sample_requested = true,
        Some(WhiteBalanceSelection::Unchanged) | None => {}
    }
    actions.white_sample_requested |= pick_white;
    if panel.shows_custom_white_balance() {
        ui.columns(2, |columns| {
            actions.edited |= number_column(&mut columns[0], "Temperature (K)", &mut panel.temperature, true);
            actions.edited |= number_column(&mut columns[1], "White balance shift", &mut panel.white_balance_shift, true);
        });
    }

    // ISO speed and brightness.
    ui.columns(2, |columns| {
        let ui = &mut columns[0];
        if docked_right(ui, |ui| reset_button(ui, capabilities.custom_iso), |ui| field_label(ui, "ISO speed")) {
            panel.reset_field(RawField::IsoSpeed);
            actions.edited = true;
        }
        let tip = if capabilities.custom_iso { ISO_TIP } else { UNAVAILABLE };
        if let Some(iso) = combo(ui, "raw_iso_speed", panel.iso_speed, &panel.iso_choices(), capabilities.custom_iso, Some(tip)) {
            panel.iso_speed = iso;
            actions.edited = true;
        }

        let ui = &mut columns[1];
        field_label(ui, "Brightness (stops)");
        let mut committed = false;
        if docked_right(ui, |ui| reset_button(ui, true), |ui| committed = number_text(ui, &mut panel.brightness, true)) {
            panel.reset_field(RawField::Brightness);
            actions.edited = true;
        }
        actions.edited |= committed | number_slider(ui, &mut panel.brightness, true);
    });

    // Detail.
    ui.add_space(9.0);
    heading(ui, "Detail");
    let mut sharpness_changed = false;
    if docked_right(
        ui,
        |ui| reset_button(ui, capabilities.sharpness),
        |ui| sharpness_changed = check_box(ui, &mut panel.sharpness_enabled, "Sharpness", capabilities.sharpness),
    ) {
        panel.reset_field(RawField::Sharpness);
        actions.edited = true;
    }
    actions.edited |= sharpness_changed;
    let sharpness = panel.sharpness_values_enabled();
    ui.columns(3, |columns| {
        actions.edited |= number_column(&mut columns[0], "Strength", &mut panel.sharpness_strength, sharpness);
        actions.edited |= number_column(&mut columns[1], "Fineness", &mut panel.sharpness_fineness, sharpness);
        actions.edited |= number_column(&mut columns[2], "Threshold", &mut panel.sharpness_threshold, sharpness);
    });

    field_label(ui, "Noise reduction");
    let noise = capabilities.noise_reduction;
    let mut committed = false;
    if docked_right(ui, |ui| reset_button(ui, noise), |ui| committed = number_text(ui, &mut panel.noise_reduction, noise)) {
        panel.reset_field(RawField::NoiseReduction);
        actions.edited = true;
    }
    actions.edited |= committed | number_slider(ui, &mut panel.noise_reduction, noise);

    ui.add_space(6.0);
    if ui.button("Reset RAW development").clicked() {
        panel.reset();
        actions.edited = true;
    }
    actions
}

/// The click on the preview picture while "Pick white" is active (`PickRawWhiteFromPreview`).
/// `picture` is the response of the image as drawn, fitted or at its natural size.
pub fn pick_white(ui: &egui::Ui, state: &mut AppState, picture: &egui::Response) {
    raw_development::sync(state);
    if !state.view.picking_raw_white {
        return;
    }
    let response = picture.interact(Sense::click());
    if response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
    }
    if !response.clicked() {
        return;
    }
    let (Some(pointer), rect) = (response.interact_pointer_pos(), picture.rect) else { return };
    let position = raw_development::picture_position(
        f64::from(rect.left()),
        f64::from(rect.top()),
        f64::from(rect.width()),
        f64::from(rect.height()),
        f64::from(pointer.x),
        f64::from(pointer.y),
    );
    if let Some((x, y)) = position {
        raw_development::try_pick_raw_white_at(state, x, y);
    }
}

/// `RawDevelopmentPanel.OutputColourLabel`: the output colour named in the export summary.
pub fn output_colour_label(state: &AppState) -> Option<String> {
    is_raw(state).then(|| state.raw.panel.output_colour_label())
}
