//! "Export multiple…": the button of the Export tab, the "Export multiple clips" dialog
//! (`ChooseBatchClips` of `MainWindow.BatchExport.cs`, `BatchVideoFormatPicker.cs`), the
//! "Cancel preparation" button of the status line and the lens preset question of a clip.

use eframe::egui::{self, Align, Color32, ComboBox, Key, Layout, RichText, ScrollArea, TextEdit};

use doublefish_core::api::VideoCodec;

use crate::app::AppState;
use crate::batch::{self, BatchVideoFormatPicker, FORMAT_FAMILIES};
use crate::export_panel as panel;
use crate::ui::{ACCENT, MUTED};

/// The fill of the clip list (the list of the Media panel has the same).
const LIST: Color32 = Color32::from_rgb(0x11, 0x1C, 0x28);

/// A drop-down over `(label, value)` pairs. True when the selection changed.
fn combo<T: PartialEq + Copy, L: AsRef<str>>(ui: &mut egui::Ui, id: &str, value: &mut T, options: &[(L, T)]) -> bool {
    let selected = options.iter().find(|(_, option)| option == value).map_or("", |(label, _)| label.as_ref());
    let mut changed = false;
    ComboBox::from_id_salt(id).selected_text(selected).width(ui.available_width()).show_ui(ui, |ui| {
        for (label, option) in options {
            if ui.selectable_label(option == value, label.as_ref()).clicked() && option != value {
                *value = *option;
                changed = true;
            }
        }
    });
    changed
}

fn field_label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(3.0);
    ui.label(RichText::new(text).color(MUTED));
}

fn primary_button(text: &str) -> egui::Button<'_> {
    egui::Button::new(RichText::new(text).color(Color32::from_rgb(0x11, 0x29, 0x23)).strong()).fill(ACCENT)
}

/// `BatchExportButton`, left of the export button. Shown when several clips could go together.
pub fn batch_button(ui: &mut egui::Ui, state: &mut AppState) {
    if !batch::shows_button(state) {
        return;
    }
    let enabled = state.editor_enabled() && !state.batch.is_preparing();
    let button = egui::Button::new("Export multiple…").min_size(egui::vec2(0.0, 30.0));
    if ui.add_enabled(enabled, button).clicked() {
        batch::export_multiple(state);
    }
}

/// `CancelBatchButton`, at the right of the status line while clips are prepared.
pub fn cancel_button(ui: &mut egui::Ui, state: &mut AppState) {
    if !state.batch.can_cancel() {
        return;
    }
    // Docked right on the line of the status text, without moving that text.
    let top = ui.cursor().min.y;
    let line = egui::Rect::from_min_max(egui::pos2(ui.max_rect().left(), top - 6.0), egui::pos2(ui.max_rect().right(), top + 16.0));
    let mut docked = ui.new_child(egui::UiBuilder::new().max_rect(line).layout(Layout::right_to_left(Align::Center)));
    if docked.add(egui::Button::new("Cancel preparation").small()).clicked() {
        batch::cancel_preparation(state);
    }
}

/// Called every frame after the window is drawn: the dialogs of a batch.
pub fn batch_dialog(ctx: &egui::Context, state: &mut AppState) {
    batch::poll(state);
    open_for_check_run(state);
    if state.batch.is_preparing() {
        // The preparation moves when the window's jobs report; look again soon in any case.
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        block_window(ctx);
    }
    if let Some(question) = state.batch.question().cloned() {
        let mut answer = None;
        egui::Modal::new(egui::Id::unique("batch_question")).show(ctx, |ui| {
            ui.set_max_width(460.0);
            ui.label(RichText::new(&question.title).size(16.0).strong());
            ui.add_space(4.0);
            ui.add(egui::Label::new(&question.message).wrap());
            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("No").clicked() || ui.input(|input| input.key_pressed(Key::Escape)) {
                    answer = Some(false);
                }
                if ui.add(primary_button("Yes")).clicked() {
                    answer = Some(true);
                }
            });
        });
        if let Some(answer) = answer {
            batch::answer_question(state, answer);
        }
        return;
    }
    if state.batch.picker.is_some() {
        picker_dialog(ctx, state);
    }
}

/// `TopBar.IsEnabled = WorkspaceGrid.IsEnabled = false`: while clips are prepared the window shows
/// them in turn and takes no clicks, except on the status line with its Cancel button.
fn block_window(ctx: &egui::Context) {
    let screen = ctx.content_rect();
    let rect = egui::Rect::from_min_max(screen.min, egui::pos2(screen.max.x, screen.max.y - 40.0));
    egui::Area::new(egui::Id::unique("batch_preparing")).order(egui::Order::Middle).fixed_pos(rect.min).show(ctx, |ui| {
        ui.allocate_rect(rect, egui::Sense::click_and_drag());
        ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(96));
    });
}

enum PickerAction {
    Continue,
    Cancel,
}

fn picker_dialog(ctx: &egui::Context, state: &mut AppState) {
    let Some(picker) = &mut state.batch.picker else { return };
    let mut action = None;
    egui::Modal::new(egui::Id::unique("batch_picker")).show(ctx, |ui| {
        ui.set_width(443.0);
        ui.label(RichText::new("Export multiple clips").size(16.0).strong());
        ui.add_space(4.0);
        ui.add(egui::Label::new("Choose clips to export. Each clip keeps its layout, corrections, and trim.").wrap());
        ui.add_space(6.0);

        let list_height = if picker.formats.as_ref().is_some_and(|formats| formats.separate) { 110.0 } else { 230.0 };
        egui::Frame::new().fill(LIST).corner_radius(4).inner_margin(4).show(ui, |ui| {
            ScrollArea::vertical().id_salt("batch_clips").max_height(list_height).auto_shrink([false, false]).show(ui, |ui| {
                ui.with_layout(Layout::top_down_justified(Align::LEFT), |ui| {
                    for (clip, selected) in picker.candidates.iter().zip(picker.selected.iter_mut()) {
                        let row = ui.selectable_label(*selected, clip.name.as_str());
                        if row.on_hover_text(&clip.path).clicked() {
                            *selected = !*selected;
                        }
                    }
                });
            });
        });

        if let Some(formats) = &mut picker.formats {
            format_picker(ui, formats);
        }

        ui.add_space(10.0);
        let can_continue = picker.selected_count() > 0;
        ui.horizontal(|ui| {
            if ui.button("Select all").clicked() {
                picker.select_all();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Cancel").clicked() || ui.input(|input| input.key_pressed(Key::Escape)) {
                    action = Some(PickerAction::Cancel);
                }
                let next = ui.add_enabled(can_continue, primary_button("Continue…"));
                if next.clicked() || (can_continue && ui.input(|input| input.key_pressed(Key::Enter))) {
                    action = Some(PickerAction::Continue);
                }
            });
        });
    });

    match action {
        Some(PickerAction::Cancel) => batch::close_picker(state),
        Some(PickerAction::Continue) => {
            let mut dialog = rfd::FileDialog::new().set_title("Choose an output folder for the selected clips");
            let current = state.export.output_folder.trim();
            if std::path::Path::new(current).is_dir() {
                dialog = dialog.set_directory(current);
            }
            match dialog.pick_folder() {
                Some(folder) => batch::start_preparation(state, &folder.to_string_lossy()),
                None => batch::close_picker(state),
            }
        }
        None => {}
    }
}

/// `BatchVideoFormatPicker`: the box, "Layout to configure" and the format fields of that layout
/// (the fields `InitializeBatchFormatEditor` leaves visible in the export panel).
fn format_picker(ui: &mut egui::Ui, formats: &mut BatchVideoFormatPicker) {
    ui.add_space(8.0);
    ui.checkbox(&mut formats.separate, "Use separate VR and Theater formats");
    if !formats.separate {
        return;
    }
    ScrollArea::vertical().id_salt("batch_formats").max_height(235.0).show(ui, |ui| {
        let mut family = formats.editing_family();
        if combo(ui, "batch_format_family", &mut family, &FORMAT_FAMILIES) {
            formats.select_family(family);
        }

        let editor = &mut formats.editor;
        field_label(ui, "Output resolution");
        let sizes = editor.size_options();
        combo(ui, "batch_output_size", &mut editor.size_option, &sizes);
        if editor.size_option == panel::CUSTOM_SIZE {
            ui.add(TextEdit::singleline(&mut editor.custom_eye_size).desired_width(f32::INFINITY));
        }

        ui.add_space(6.0);
        ui.label(RichText::new("Video format").strong());
        field_label(ui, "Video encoder");
        let mut codec = editor.codec;
        if combo(ui, "batch_video_encoder", &mut codec, &panel::CODECS) {
            editor.set_codec(codec, false);
        }
        let (pro_res, dpx) = (editor.codec == VideoCodec::ProRes422HQ, editor.codec == VideoCodec::DpxSequence);
        let hevc = matches!(editor.codec, VideoCodec::H265 | VideoCodec::H265Nvenc);
        if !dpx {
            field_label(ui, "File container");
            ui.add_enabled_ui(!pro_res, |ui| combo(ui, "batch_file_container", &mut editor.container, &panel::CONTAINERS));
        }
        if !pro_res {
            field_label(ui, "Bit depth");
            let options = editor.depth_options();
            ui.add_enabled_ui(!hevc || !editor.hevc444, |ui| combo(ui, "batch_bit_depth", &mut editor.depth, options));
        }
        if hevc {
            ui.checkbox(&mut editor.hevc444, "4:4:4 chroma (10-bit)");
        }
    });
}

/// A check run can ask for the dialog: `DOUBLEFISH_CHECK_BATCH_DIALOG=1` opens the clip picker
/// once the clip and its folder are ready (`formats` also ticks the format box, `prepare:<folder>`
/// starts the preparation of all clips), so that `--screenshot` shows it. Not a user feature.
fn open_for_check_run(state: &mut AppState) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.load(Ordering::Relaxed) {
        return;
    }
    let Ok(wanted) = std::env::var("DOUBLEFISH_CHECK_BATCH_DIALOG") else {
        DONE.store(true, Ordering::Relaxed);
        return;
    };
    if !state.editor_enabled() || !batch::shows_button(state) {
        return;
    }
    DONE.store(true, Ordering::Relaxed);
    batch::export_multiple(state);
    if let Some(picker) = &mut state.batch.picker {
        picker.select_all();
        if let Some(formats) = picker.formats.as_mut().filter(|_| wanted == "formats") {
            formats.separate = true;
        }
    }
    // `prepare:<folder>` goes on as "Continue…" with that output folder would.
    if let Some(folder) = wanted.strip_prefix("prepare:") {
        batch::start_preparation(state, folder);
    }
}
