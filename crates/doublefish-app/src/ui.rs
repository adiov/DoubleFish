//! The window: `MainWindow.xaml`, `ExportPanel.xaml`, `EyeEditor.xaml` and `AngleEditor.xaml`
//! drawn with egui. All behaviour is in `app.rs` and the model modules; this file lays the
//! state out and forwards clicks.

use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, ComboBox, CornerRadius, Frame, Key, Layout, Margin, RichText, ScrollArea, Sense, Stroke,
    TextEdit, TextureHandle, TextureOptions, Vec2,
};

use doublefish_core::api::{RateControlMode, VideoCodec, VideoOutputLayout};

use crate::app::{AppState, Confirmation, EditorTab};
use crate::export_panel::{self as panel, PanelEffects, StillFormat};
use crate::headset::HeadsetPreview;
#[path = "headset_ui.rs"]
mod headset_ui;
use crate::library::{LENS_FILTERS, MEDIA_FILTERS};
use crate::session::{AngleField, ColourChoice, EyeFields, PreviewWidthChoice, LENS_MASK_MODES, PROJECTION_MODES};
use crate::stereo_ui;

pub const BACKGROUND: Color32 = Color32::from_rgb(0x11, 0x19, 0x23);
pub const PANEL: Color32 = Color32::from_rgb(0x19, 0x25, 0x32);
pub const MUTED: Color32 = Color32::from_rgb(0xA9, 0xB8, 0xC6);
pub const ACCENT: Color32 = Color32::from_rgb(0x76, 0xDF, 0xC3);
pub const TEXT: Color32 = Color32::from_rgb(0xE7, 0xED, 0xF1);
const FIELD: Color32 = Color32::from_rgb(0x11, 0x1C, 0x28);
const WELL: Color32 = Color32::from_rgb(0x0C, 0x14, 0x1F);
const BUTTON: Color32 = Color32::from_rgb(0x27, 0x39, 0x4A);
const BORDER: Color32 = Color32::from_rgb(0x3D, 0x51, 0x64);
const NOTICE_FILL: Color32 = Color32::from_rgb(0x33, 0x2B, 0x21);
const NOTICE_TEXT: Color32 = Color32::from_rgb(0xFF, 0xE0, 0xA3);
const CONTROL_HEIGHT: f32 = 32.0;
const CONTROL_GAP: f32 = 8.0;

/// Options of the command line that drive the window for a check run.
#[derive(Clone, Debug, Default)]
pub struct WindowOptions {
    /// Media to open at start.
    pub open: Vec<String>,
    /// Save a picture of the window here once the preview is ready (or the wait ran out), then close.
    pub screenshot: Option<String>,
    /// Close after this many seconds.
    pub exit_after: Option<f64>,
    /// The editor tab to show.
    pub tab: Option<EditorTab>,
    /// Show the preview at its natural size ("Actual pixels").
    pub actual_pixels: bool,
}

pub struct DoubleFishApp {
    pub state: AppState,
    texture: Option<TextureHandle>,
    texture_version: u64,
    lookaround: crate::lookaround::LookAround,
    headset: Option<HeadsetPreview>,
    headset_rate: headset_ui::PlaybackRate,
    headset_start_error: Option<String>,
    options: WindowOptions,
    started: Instant,
    screenshot_requested: bool,
    screenshot: std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<egui::ColorImage>>>>,
    frames: u64,
}

impl DoubleFishApp {
    pub fn new(creation: &eframe::CreationContext<'_>, mut state: AppState, options: WindowOptions) -> DoubleFishApp {
        apply_style(&creation.egui_ctx);
        if state.ffmpeg_setup.visible() {
            state.ffmpeg_setup.defer_open(options.open.clone());
        } else if options.open.is_empty() {
            state.restore_last_folder();
        } else {
            state.open_paths(options.open.clone());
        }
        if let Some(tab) = options.tab {
            state.tab = tab;
        }
        state.zoom_actual_pixels = options.actual_pixels;
        DoubleFishApp {
            state,
            texture: None,
            texture_version: u64::MAX,
            lookaround: crate::lookaround::LookAround::new(creation.wgpu_render_state.clone()),
            headset: None,
            headset_rate: Default::default(),
            headset_start_error: None,
            options,
            started: Instant::now(),
            screenshot_requested: false,
            screenshot: Default::default(),
            frames: 0,
        }
    }
}

pub(crate) fn apply_style(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        let visuals = &mut style.visuals;
        visuals.dark_mode = true;
        visuals.panel_fill = BACKGROUND;
        visuals.window_fill = PANEL;
        visuals.extreme_bg_color = FIELD;
        visuals.override_text_color = Some(TEXT);
        visuals.selection.bg_fill = Color32::from_rgb(0x28, 0x4A, 0x48);
        visuals.selection.stroke = Stroke::new(1.0, ACCENT);
        visuals.hyperlink_color = ACCENT;
        for widget in [&mut visuals.widgets.inactive, &mut visuals.widgets.hovered, &mut visuals.widgets.active, &mut visuals.widgets.open] {
            widget.weak_bg_fill = BUTTON;
            widget.bg_fill = BUTTON;
            widget.bg_stroke = Stroke::new(1.0, BORDER);
            widget.corner_radius = CornerRadius::same(4);
        }
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::WHITE);
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x2A, 0x3A, 0x4B));
        style.spacing.item_spacing = Vec2::new(CONTROL_GAP, 6.0);
        style.spacing.button_padding = Vec2::new(12.0, 5.0);
        style.spacing.interact_size.y = CONTROL_HEIGHT;
    });
}

fn card() -> Frame {
    Frame::new().fill(PANEL).corner_radius(CornerRadius::same(10)).inner_margin(Margin::same(12))
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(16.0).strong());
}

fn field_label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(3.0);
    ui.label(RichText::new(text).color(MUTED));
}

fn muted(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).color(MUTED));
}

pub(crate) fn primary_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(text).color(Color32::from_rgb(0x11, 0x29, 0x23)).strong()).fill(ACCENT))
}

pub(crate) fn button_label_width(ui: &egui::Ui, text: &str) -> f32 {
    let font = egui::TextStyle::Button.resolve(ui.style());
    ui.painter().layout_no_wrap(text.to_owned(), font, TEXT).size().x.ceil()
}

fn text_field(ui: &mut egui::Ui, text: &mut String) -> egui::Response {
    ui.add(TextEdit::singleline(text).desired_width(f32::INFINITY))
}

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

impl eframe::App for DoubleFishApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.frames += 1;
        self.state.handle_events();
        self.state.tick();

        self.handle_window_input(&ctx);
        self.update_texture(&ctx);
        self.draw(ui);
        self.draw_dialogs(&ctx);
        self.update_headset(&ctx);
        self.drive_check_run(&ctx);
        if let Some(wait) = self.state.preview_due_in() {
            ctx.request_repaint_after(wait);
        }
    }
}

impl DoubleFishApp {
    fn handle_window_input(&mut self, ctx: &egui::Context) {
        // Files and folders dropped on the window.
        let dropped: Vec<String> = ctx.input(|input| {
            input.raw.dropped_files.iter().map(|file| file.path().to_string_lossy().into_owned()).filter(|path| !path.is_empty()).collect()
        });
        // Nothing is opened while a batch is prepared (`DragOver` and `Drop` of the WPF window).
        let busy = self.state.closing || self.state.ffmpeg_setup.visible() || self.state.batch.is_preparing();
        if !dropped.is_empty() && !busy {
            self.state.open_paths(dropped);
        }

        // Ctrl+O folder, Ctrl+U videos, Ctrl+I photos, Ctrl+D zoom, F5 refresh, Ctrl+E export.
        // Not while the top bar is disabled (batch preparation) or a question is in front, and
        // only with the command key alone (`OnPreviewKeyDown`).
        let blocked = busy
            || self.state.batch.picker.is_some()
            || self.state.pending_export.is_some()
            || self.state.close_question.is_some();
        let (folder, videos, photos, zoom, refresh, export) = ctx.input(|input| {
            if blocked {
                return (false, false, false, false, false, false);
            }
            let command = input.modifiers.command && !input.modifiers.shift && !input.modifiers.alt;
            (
                command && input.key_pressed(Key::O),
                command && input.key_pressed(Key::U),
                command && input.key_pressed(Key::I),
                command && input.key_pressed(Key::D),
                input.key_pressed(Key::F5) && !input.modifiers.any(),
                command && input.key_pressed(Key::E),
            )
        });
        if folder {
            self.choose_folder();
        }
        if videos {
            self.state.library.media_filter = 1;
        }
        if photos {
            self.state.library.media_filter = 2;
        }
        if zoom && self.state.editor_enabled() && !self.lookaround.active(&self.state) {
            self.state.zoom_actual_pixels = !self.state.zoom_actual_pixels;
        }
        if refresh && self.state.editor_enabled() {
            self.state.render_preview_now();
        }
        if export && self.state.editor_enabled() {
            self.state.tab = EditorTab::Export;
        }

        // Closing: exports in progress ask first.
        if ctx.input(|input| input.viewport().close_requested()) && !self.state.close_requested() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        if self.state.closing && self.state.allow_close {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn update_texture(&mut self, ctx: &egui::Context) {
        if self.texture_version == self.state.picture_version {
            return;
        }
        self.texture_version = self.state.picture_version;
        self.texture = self.state.picture.as_ref().map(|picture| {
            match &mut self.texture {
                Some(texture) if texture.size() == picture.size => {
                    texture.set_partial([0, 0], picture.clone(), TextureOptions::LINEAR);
                    texture.clone()
                }
                _ => ctx.load_texture("preview", picture.clone(), TextureOptions::LINEAR),
            }
        });
    }

    fn choose_files(&mut self) {
        let files = rfd::FileDialog::new()
            .set_title("Open dual-fisheye videos or photos")
            .add_filter("Supported media", &["mp4", "mov", "mkv", "mxf", "crm", "jpg", "jpeg"])
            .add_filter("Video and camera RAW", &["mp4", "mov", "mkv", "mxf", "crm"])
            .add_filter("JPEG photos", &["jpg", "jpeg"])
            .add_filter("All files", &["*"])
            .pick_files();
        if let Some(files) = files {
            self.state.open_paths(files.iter().map(|path| path.to_string_lossy().into_owned()).collect());
        }
    }

    fn choose_folder(&mut self) {
        let mut dialog = rfd::FileDialog::new().set_title("Open a folder of fisheye videos or photos");
        if let Some(folder) = &self.state.library.working_folder {
            dialog = dialog.set_directory(folder);
        }
        if let Some(folder) = dialog.pick_folder() {
            self.state.open_folder(folder.to_string_lossy().into_owned(), None);
        }
    }

    // ---- layout --------------------------------------------------------------------------

    fn draw(&mut self, ui: &mut egui::Ui) {
        let outer = Frame::new().fill(BACKGROUND).inner_margin(Margin { left: 20, right: 20, top: 14, bottom: 11 });
        egui::CentralPanel::default().frame(outer).show(ui, |ui| {
            egui::Panel::top("top_bar").frame(Frame::new()).show_separator_line(false).show(ui, |ui| {
                self.top_bar(ui);
                self.update_notice(ui);
                ui.add_space(12.0);
            });
            egui::Panel::bottom("status_line").frame(Frame::new()).show_separator_line(false).show(ui, |ui| {
                ui.add_space(6.0);
                self.headset_status(ui);
                crate::batch_ui::cancel_button(ui, &mut self.state);
                let response = ui.add(egui::Label::new(RichText::new(&self.state.status).color(MUTED)).wrap());
                if let Some(details) = &self.state.status_tooltip {
                    response.on_hover_text(details);
                }
            });

            egui::Panel::left("media_column")
                .frame(Frame::new().inner_margin(Margin { right: 10, ..Margin::ZERO }))
                .show_separator_line(false)
                .default_size(252.0)
                .min_size(195.0)
                .show(ui, |ui| self.media_column(ui));

            if self.state.shows_start_panel() {
                egui::CentralPanel::default().frame(card().stroke(Stroke::new(1.0, Color32::from_rgb(0x33, 0x4B, 0x59)))).show(ui, |ui| {
                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space((ui.available_height() / 2.0 - 40.0).max(0.0));
                            ui.label(RichText::new("Drop media here").size(24.0).strong());
                            ui.label(RichText::new("Add fisheye videos, JPEG photos, or a folder.").size(15.0).color(MUTED));
                        });
                    });
                });
                return;
            }

            if self.state.editor_enabled() {
                egui::Panel::right("editor_column")
                    .frame(Frame::new().inner_margin(Margin { left: 10, ..Margin::ZERO }))
                    .show_separator_line(false)
                    .default_size(348.0)
                    .min_size(302.0)
                    .show(ui, |ui| {
                        card().inner_margin(Margin::same(9)).show(ui, |ui| {
                            ui.set_min_height(ui.available_height());
                            self.editor(ui);
                        });
                    });
            }

            egui::CentralPanel::default().frame(Frame::new()).show(ui, |ui| {
                if !self.state.queue.jobs.is_empty() {
                    egui::Panel::bottom("queue_panel")
                        .frame(Frame::new().inner_margin(Margin { top: 10, ..Margin::ZERO }))
                        .show_separator_line(false)
                        .default_size(158.0)
                        .min_size(112.0)
                        .show(ui, |ui| {
                            card().show(ui, |ui| {
                                ui.set_min_height(ui.available_height());
                                self.queue_panel(ui);
                            });
                        });
                }
                egui::CentralPanel::default().frame(card()).show(ui, |ui| self.preview_panel(ui));
            });
        });
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("DoubleFish").size(23.0).strong());
                if !self.state.shows_start_panel() {
                    let response = ui.add(egui::Label::new(RichText::new(&self.state.clip_details).color(MUTED)).truncate());
                    if let Some(path) = &self.state.clip_tooltip {
                        response.on_hover_text(path);
                    }
                }
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.state.editor_enabled() && ui.button("Export…").clicked() {
                    self.state.tab = EditorTab::Export;
                }
                ui.add_space(6.0);
                crate::menus::menu_bar(ui, &mut self.state);
            });
        });
    }

    fn update_notice(&mut self, ui: &mut egui::Ui) {
        let Some(release) = &self.state.update else { return };
        ui.add_space(6.0);
        let (open, dismiss) = ui.horizontal(|ui| {
            ui.label(RichText::new(format!("DoubleFish {} is available.", release.version())).color(ACCENT));
            let open = ui.link("View release").on_hover_text(release.url()).clicked();
            (open, ui.small_button("Dismiss").clicked())
        }).inner;
        if open && crate::platform::open_path(&release.url(), false).is_err() {
            self.state.set_status(format!("Couldn’t open {}.", release.url()));
        }
        if dismiss {
            self.state.update = None;
        }
    }

    fn media_column(&mut self, ui: &mut egui::Ui) {
        let has_metadata = self.state.session.as_ref().is_some_and(|session| !session.clip.metadata.is_empty());
        if has_metadata {
            egui::Panel::bottom("metadata_panel")
                .frame(Frame::new().inner_margin(Margin { top: 9, ..Margin::ZERO }))
                .show_separator_line(false)
                .default_size(260.0)
                .min_size(160.0)
                .show(ui, |ui| {
                    card().show(ui, |ui| {
                        ui.set_min_height(ui.available_height());
                        heading(ui, "Metadata");
                        ScrollArea::vertical().id_salt("metadata_rows").auto_shrink([false, false]).show(ui, |ui| {
                            if let Some(session) = &self.state.session {
                                egui::Grid::new("metadata_grid").num_columns(2).striped(false).min_col_width(80.0).show(ui, |ui| {
                                    for (label, value) in &session.clip.metadata {
                                        ui.label(RichText::new(label).color(MUTED).size(12.0));
                                        ui.add(egui::Label::new(RichText::new(value).size(12.0)).wrap());
                                        ui.end_row();
                                    }
                                });
                            }
                        });
                    });
                });
        }

        egui::CentralPanel::default().frame(card()).show(ui, |ui| {
            let has_library = !self.state.library.clips.is_empty();
            ui.horizontal_wrapped(|ui| {
                heading(ui, "Media");
                if has_library {
                    crate::library_ui::view_switch(ui, &mut self.state.library.compact);
                }
            });
            let width = ui.available_width();
            let file_label_width = button_label_width(ui, "Open file…");
            let folder_label_width = button_label_width(ui, "Open folder…");
            let inset = ((width - CONTROL_GAP - file_label_width - folder_label_width) / 2.0).floor() - 1.0;
            let side_by_side = inset >= 2.0 * ui.spacing().button_padding.x;
            let file_width = if side_by_side { file_label_width + inset } else { width };
            let folder_width = if side_by_side { folder_label_width + inset } else { width };
            ui.horizontal_wrapped(|ui| {
                if ui.add_sized([file_width, CONTROL_HEIGHT], egui::Button::new("Open file…")).clicked() {
                    self.choose_files();
                }
                if ui.add_sized([folder_width, CONTROL_HEIGHT], egui::Button::new("Open folder…")).clicked() {
                    self.choose_folder();
                }
            });
            if !has_library {
                return;
            }
            ui.columns(2, |columns| {
                combo(&mut columns[0], "media_filter", &mut self.state.library.media_filter, &MEDIA_FILTERS);
                combo(&mut columns[1], "lens_filter", &mut self.state.library.lens_filter, &LENS_FILTERS);
            });
            let summary = self.state.library.summary();
            egui::Panel::bottom("clip_browser_summary").frame(Frame::new()).show_separator_line(false).show(ui, |ui| {
                ui.label(RichText::new(summary).color(MUTED).size(12.0));
            });
            crate::library_ui::clip_browser(ui, &mut self.state);
        });
    }

    // ---- preview -------------------------------------------------------------------------

    fn preview_panel(&mut self, ui: &mut egui::Ui) {
        let enabled = self.state.editor_enabled();
        if enabled {
            egui::Panel::top("preview_options").frame(Frame::new()).show_separator_line(false).show(ui, |ui| {
                self.preview_options(ui);
                ui.add_space(4.0);
            });
        }
        if self.state.has_playback_controls() {
            egui::Panel::bottom("playback_controls").frame(Frame::new()).show_separator_line(false).show(ui, |ui| {
                ui.add_space(8.0);
                self.playback_controls(ui);
            });
        }
        let well = Frame::new().fill(WELL).corner_radius(CornerRadius::same(6));
        egui::CentralPanel::default().frame(well).show(ui, |ui| {
            let Some(texture) = self.texture.clone() else {
                self.preview_hint(ui);
                return;
            };
            if self.lookaround.active(&self.state) {
                if self.state.picture_is_spherical {
                    self.lookaround.paint(ui, &texture, &self.state);
                }
                self.preview_hint(ui);
                return;
            }
            let size = texture.size_vec2();
            if self.state.zoom_actual_pixels {
                let natural = size / ui.ctx().pixels_per_point();
                let available = ui.available_size();
                // `CanPanPreview`: the picture is larger than the view.
                let pans = natural.x > available.x + 0.5 || natural.y > available.y + 0.5;
                let picking = self.state.view.picking_raw_white;
                let scrolled = ScrollArea::both().id_salt("preview_scroll").auto_shrink([false, false]).scroll_source(egui::scroll_area::ScrollSource::ALL).show(ui, |ui| {
                    // A picture smaller than the view sits in its middle.
                    let margin = ((available - natural) / 2.0).max(Vec2::ZERO);
                    let place = egui::Rect::from_min_size(ui.max_rect().min + margin, natural);
                    let picture = ui.put(place, egui::Image::new(&texture).fit_to_exact_size(natural));
                    if pans && !picking && picture.hovered() {
                        let held = ui.input(|input| input.pointer.primary_down());
                        ui.ctx().set_cursor_icon(if held { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
                    }
                    crate::raw_ui::pick_white(ui, &mut self.state, &picture);
                });
                if pans {
                    // The navigator (`PreviewNavigator`): the whole picture, at most 130 × 80, with
                    // the part on screen outlined.
                    let view = scrolled.inner_rect;
                    let scale = (130.0 / natural.x).min(80.0 / natural.y);
                    let map = egui::Rect::from_min_size(view.right_bottom() - natural * scale - Vec2::splat(12.0), natural * scale);
                    let painter = ui.painter();
                    painter.rect_filled(map.expand(2.0), CornerRadius::same(3), Color32::from_black_alpha(190));
                    let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    painter.image(texture.id(), map, whole, Color32::WHITE);
                    let shown = egui::Rect::from_min_size(map.min + scrolled.state.clamped_offset() * scale, view.size().min(natural) * scale);
                    painter.rect_stroke(shown.intersect(map), CornerRadius::ZERO, Stroke::new(1.5, ACCENT), egui::StrokeKind::Inside);
                }
            } else {
                let available = ui.available_size();
                let scale = (available.x / size.x).min(available.y / size.y).max(0.0);
                ui.centered_and_justified(|ui| {
                    let picture = ui.add(egui::Image::new(&texture).fit_to_exact_size(size * scale));
                    crate::raw_ui::pick_white(ui, &mut self.state, &picture);
                });
            }
            if self.state.preview_hint.is_some() {
                self.preview_hint(ui);
            }
        });
    }

    fn preview_hint(&self, ui: &mut egui::Ui) {
        if let Some(hint) = &self.state.preview_hint {
            // Wrapped and centred, with a margin of 12 (long texts: a video that cannot be decoded).
            let rect = ui.max_rect().shrink(12.0);
            let mut job = egui::text::LayoutJob::simple(hint.clone(), egui::FontId::proportional(14.0), MUTED, rect.width().max(40.0));
            job.halign = Align::Center;
            let galley = ui.painter().layout_job(job);
            let position = egui::pos2(rect.center().x, rect.center().y - galley.size().y / 2.0);
            ui.painter().galley(position, galley, MUTED);
        }
    }

    fn preview_options(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            heading(ui, "Preview");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = CONTROL_GAP;
                let mut show_source = self.state.view.show_source;
                let original = ui.selectable_value(&mut show_source, true, "Original").on_hover_text("View the original fisheye image");
                let projected =
                    ui.selectable_value(&mut show_source, false, "Projected").on_hover_text("View the image in the selected VR format");
                if projected.clicked() || original.clicked() {
                    self.lookaround.disable();
                }
                if (original.changed() || projected.changed()) && show_source != self.state.view.show_source {
                    self.state.view.show_source = show_source;
                    self.state.schedule_preview();
                }
            });
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = CONTROL_GAP;
                self.lookaround.controls(ui, &self.state);
                if !self.lookaround.active(&self.state) {
                    ui.selectable_value(&mut self.state.zoom_actual_pixels, false, "Fit")
                        .on_hover_text("Fit the image in the preview area (Ctrl+D to switch)");
                    ui.selectable_value(&mut self.state.zoom_actual_pixels, true, "Actual pixels")
                        .on_hover_text("View rendered pixels at their natural size (Ctrl+D to switch)");
                }
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Refresh").on_hover_text("Refresh the preview (F5)").clicked() {
                    self.state.render_preview_now();
                }
            });
        });
        ui.separator();
        egui::CollapsingHeader::new("Preview quality").id_salt("preview_quality").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    muted(ui, "Preview width");
                    let native = self
                        .state
                        .session
                        .as_ref()
                        .is_some_and(|session| session.native_preview_available(self.state.view.show_source, &self.state.export));
                    let raw = self.state.session.as_ref().is_some_and(|session| session.clip.is_cinema_raw);
                    let mut widths = vec![PreviewWidthChoice::Px640, PreviewWidthChoice::Px1000, PreviewWidthChoice::Px1600];
                    if raw {
                        widths.push(PreviewWidthChoice::Raw2048);
                    }
                    if native {
                        widths.extend([PreviewWidthChoice::Full, PreviewWidthChoice::Half, PreviewWidthChoice::Quarter]);
                    }
                    ui.scope(|ui| {
                        ui.set_width(110.0);
                        let selected = self.state.view.width;
                        let mut chosen = None;
                        ComboBox::from_id_salt("preview_width").selected_text(selected.label()).width(ui.available_width()).show_ui(ui, |ui| {
                            for width in widths {
                                let mut entry = ui.selectable_label(width == selected, width.label());
                                let tooltip = match width {
                                    PreviewWidthChoice::Full => Some("Preview at the full source width"),
                                    PreviewWidthChoice::Half => Some("Preview at half the source width"),
                                    PreviewWidthChoice::Quarter => Some("Preview at a quarter of the source width"),
                                    _ => None,
                                };
                                if let Some(tooltip) = tooltip {
                                    entry = entry.on_hover_text(tooltip);
                                }
                                if entry.clicked() && width != selected {
                                    chosen = Some(width);
                                }
                            }
                        });
                        if let Some(width) = chosen {
                            self.state.view.width = width;
                            self.state.schedule_preview();
                        }
                    });
                });
                crate::raw_ui::preview_scale(ui, &mut self.state);
            });
        });
        egui::CollapsingHeader::new("Headset preview").id_salt("headset_preview").show(ui, |ui| {
            self.headset_controls(ui);
        });
    }

    fn playback_controls(&mut self, ui: &mut egui::Ui) {
        let Some(session) = &self.state.session else { return };
        let maximum = session.timeline_maximum();
        let (elapsed, timecode) = session.frame_clock();
        let track = session.trim_track();
        let mut position = session.timeline;

        if stereo_ui::reviewing(&self.state) {
            ui.add_space(stereo_ui::MARKER_HEIGHT);
        }
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(elapsed).monospace().color(MUTED)).on_hover_text("Elapsed clip time");
                if let Some(timecode) = timecode {
                    ui.label(RichText::new(timecode).monospace().color(ACCENT))
                        .on_hover_text("Source timecode calculated at the clip’s reported frame rate");
                }
                ui.spacing_mut().slider_width = (ui.available_width() - 8.0).max(60.0);
                let slider = ui.add(egui::Slider::new(&mut position, 0.0..=maximum.max(0.000_001)).show_value(false));
                if slider.changed() {
                    if let Some(session) = &mut self.state.session {
                        session.timeline = position.clamp(0.0, maximum);
                    }
                    self.state.timeline_moved();
                }
                if slider.drag_stopped() {
                    self.state.timeline_released();
                }
                stereo_ui::timeline_markers(ui, &mut self.state, slider.rect, maximum);
                // The trim track under the slider.
                if let Some((start, end)) = track {
                    let rect = slider.rect;
                    let (left, right) = (rect.left() + 6.0, rect.right() - 6.0);
                    let at = |fraction: f64| left + (right - left) * fraction as f32;
                    let y = rect.bottom() + 2.0;
                    let (from, to) = (at(start.unwrap_or(0.0)), at(end.unwrap_or(1.0)));
                    let painter = ui.painter();
                    painter.line_segment([egui::pos2(from, y), egui::pos2(to.max(from), y)], Stroke::new(2.0, ACCENT));
                    for marker in [start.map(|_| from), end.map(|_| to)].into_iter().flatten() {
                        painter.line_segment([egui::pos2(marker, y - 3.0), egui::pos2(marker, y + 3.0)], Stroke::new(2.0, ACCENT));
                    }
                }
            });
        });

        const PLAY_WIDTH: f32 = 66.0;
        let transport_width = 4.0 * (CONTROL_HEIGHT + CONTROL_GAP) + PLAY_WIDTH;
        let trim_width = ["Set in", "Set out", "Clear trim"].iter().map(|label| {
            button_label_width(ui, label) + 2.0 * ui.spacing().button_padding.x
        }).sum::<f32>() + 2.0 * CONTROL_GAP;
        let audio_width = button_label_width(ui, "Mute") + 100.0;
        let available_width = ui.available_width();
        let group = Layout::left_to_right(Align::Center).with_main_wrap(true);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            ui.allocate_ui_with_layout([transport_width.min(available_width), CONTROL_HEIGHT].into(), group, |ui| {
                ui.spacing_mut().item_spacing.x = CONTROL_GAP;
                ui.spacing_mut().button_padding.x = 8.0;
                let step_size = Vec2::splat(CONTROL_HEIGHT);
                if ui.add_sized(step_size, egui::Button::new("|‹")).on_hover_text("First frame").clicked() {
                    self.state.seek_boundary(false);
                }
                if ui.add_sized(step_size, egui::Button::new("‹")).on_hover_text("Previous frame").clicked() {
                    self.state.step_frame(-1);
                }
                let label = if self.state.is_playing() { "Pause" } else { "Play" };
                let play = egui::Button::new(RichText::new(label).color(Color32::from_rgb(0x11, 0x29, 0x23)).strong()).fill(ACCENT);
                if ui.add_sized([PLAY_WIDTH, CONTROL_HEIGHT], play).clicked() {
                    self.state.toggle_playback();
                }
                if ui.add_sized(step_size, egui::Button::new("›")).on_hover_text("Next frame").clicked() {
                    self.state.step_frame(1);
                }
                if ui.add_sized(step_size, egui::Button::new("›|")).on_hover_text("Last frame").clicked() {
                    self.state.seek_boundary(true);
                }
            });
            ui.allocate_ui_with_layout([trim_width.min(available_width), CONTROL_HEIGHT].into(), group, |ui| {
                ui.spacing_mut().item_spacing.x = CONTROL_GAP;
                if ui.button("Set in").clicked() {
                    self.state.mark(false);
                }
                if ui.button("Set out").clicked() {
                    self.state.mark(true);
                }
                let has_trim = self.state.session.as_ref().is_some_and(|session| session.has_trim());
                if ui.add_enabled(has_trim, egui::Button::new("Clear trim")).clicked() {
                    self.state.clear_trim();
                }
            });
            ui.allocate_ui_with_layout([audio_width.min(available_width), CONTROL_HEIGHT].into(), group, |ui| {
                ui.spacing_mut().item_spacing.x = CONTROL_GAP;
                crate::audio_ui::volume_controls(ui, &mut self.state);
            });
        });

        let summary = self.state.session.as_ref().and_then(|session| session.trim_summary()).map(|(summary, _)| summary);
        ui.add(egui::Label::new(RichText::new(summary.unwrap_or_default()).color(MUTED).size(12.0)).wrap());
    }

    // ---- export queue --------------------------------------------------------------------

    fn queue_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            heading(ui, "Export queue");
            if self.state.selected_job_can_cancel() {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Cancel job").clicked() {
                        self.state.cancel_selected_job();
                    }
                });
            }
        });
        let mut select = None;
        let mut open: Option<(u64, bool)> = None;
        let scroll_to = self.state.scroll_to_job.take();
        Frame::new().fill(FIELD).inner_margin(Margin::same(4)).show(ui, |ui| {
            ScrollArea::vertical().id_salt("export_queue").auto_shrink([false, false]).show(ui, |ui| {
                for job in &self.state.queue.jobs {
                    let selected = self.state.selected_job == Some(job.id);
                    let fill = if selected { Color32::from_rgb(0x25, 0x36, 0x47) } else { Color32::TRANSPARENT };
                    let row = Frame::new().fill(fill).inner_margin(Margin::symmetric(7, 4)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(egui::Label::new(RichText::new(job.file_name()).strong()).truncate().selectable(false));
                        ui.add(egui::Label::new(RichText::new(&job.status).size(12.0)).wrap().selectable(false));
                        ui.add(egui::ProgressBar::new((job.percent / 100.0) as f32).desired_height(4.0).fill(ACCENT));
                        if job.is_complete {
                            ui.horizontal_wrapped(|ui| {
                                if ui.button(job.open_label()).clicked() {
                                    open = Some((job.id, false));
                                }
                                if ui.button("Show in folder").clicked() {
                                    open = Some((job.id, true));
                                }
                            });
                        }
                    });
                    let response = row.response.interact(Sense::click()).on_hover_text(job.description());
                    if scroll_to == Some(job.id) {
                        response.scroll_to_me(None);
                    }
                    if response.clicked() {
                        select = Some(job.id);
                    }
                }
            });
        });
        if let Some(id) = select {
            self.state.selected_job = Some(id);
        }
        if let Some((id, reveal)) = open {
            self.state.open_export_result(id, reveal);
        }
    }

    // ---- editor --------------------------------------------------------------------------

    fn editor(&mut self, ui: &mut egui::Ui) {
        let raw = self.state.session.as_ref().is_some_and(|session| session.clip.is_cinema_raw);
        let tabs = [
            (EditorTab::Correction, "Correction"),
            (EditorTab::RawDevelopment, "RAW Dev"),
            (EditorTab::Colour, "Colour"),
            (EditorTab::Export, "Export"),
        ];
        let tabs = tabs.into_iter().filter(|(tab, _)| raw || *tab != EditorTab::RawDevelopment);
        ui.horizontal_wrapped(|ui| {
            let gap = 6.0;
            let count = tabs.clone().count() as f32;
            let text_width = tabs.clone().map(|(_, text)| button_label_width(ui, text)).sum::<f32>();
            let available_width = ui.available_width() - 2.0;
            let label_inset = ((available_width - text_width - gap * (count - 1.0)) / count).floor().max(12.0);
            // Share the leftover width while keeping the longer labels readable in the RAW layout.
            ui.spacing_mut().item_spacing.x = gap;
            ui.spacing_mut().button_padding.x = (label_inset / 2.0).floor().min(12.0);
            for (value, text) in tabs {
                let selected = self.state.tab == value;
                let label = RichText::new(text).color(if selected { TEXT } else { MUTED });
                let width = button_label_width(ui, text) + label_inset;
                let button = egui::Button::selectable(selected, label).min_size(Vec2::new(width, 36.0));
                if ui.add(button).clicked() {
                    self.state.tab = value;
                }
            }
        });
        ui.add_space(8.0);
        match self.state.tab {
            EditorTab::Correction if stereo_ui::reviewing(&self.state) => {
                stereo_ui::review(ui, &mut self.state);
            }
            EditorTab::Correction => {
                ScrollArea::vertical().id_salt("correction_tab").auto_shrink([false, false]).show(ui, |ui| self.correction_tab(ui));
            }
            EditorTab::RawDevelopment => {
                ScrollArea::vertical().id_salt("raw_tab").auto_shrink([false, false]).show(ui, |ui| crate::raw_ui::raw_tab(ui, &mut self.state));
            }
            EditorTab::Colour => {
                ScrollArea::vertical().id_salt("colour_tab").auto_shrink([false, false]).show(ui, |ui| self.colour_tab(ui));
            }
            EditorTab::Export => self.export_tab(ui),
        }
    }

    fn correction_tab(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Lens calibration");
        if let Some(session) = &self.state.session {
            ui.add(egui::Label::new(RichText::new(session.calibration_status()).color(MUTED)).wrap());
        }
        let advanced_first = self.state.session.as_ref().is_some_and(|session| session.needs_lens_setup());
        if advanced_first {
            self.advanced_corrections(ui);
            self.common_corrections(ui);
        } else {
            self.common_corrections(ui);
            self.advanced_corrections(ui);
        }
    }

    fn common_corrections(&mut self, ui: &mut egui::Ui) {
        crate::corrections_ui::parallax_section(ui, &mut self.state);
        ui.add_space(12.0);
        ui.separator();
        ui.add_space(4.0);
        heading(ui, "Automatic horizon");
        let mut changed = false;
        if let Some(session) = &mut self.state.session {
            let available = session.clip.has_camera_attitude;
            let tooltip = if available {
                "Level the selected axes using the clip’s recorded camera attitude."
            } else {
                "Camera attitude is unavailable for this clip."
            };
            ui.add_enabled_ui(available, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    changed |= ui.checkbox(&mut session.auto_tilt, "Tilt").on_hover_text(tooltip).on_disabled_hover_text(tooltip).changed();
                    changed |= ui.checkbox(&mut session.auto_roll, "Roll").on_hover_text(tooltip).on_disabled_hover_text(tooltip).changed();
                });
            });
        }
        if changed {
            self.state.schedule_preview();
        }
        crate::corrections_ui::stabilization_section(ui, &mut self.state);
    }

    fn advanced_corrections(&mut self, ui: &mut egui::Ui) {
        ui.add_space(12.0);
        let Some(session) = &self.state.session else { return };
        let open = session.advanced_open;
        let header = egui::CollapsingHeader::new("Advanced corrections").id_salt("advanced_corrections").open(Some(open)).show(ui, |ui| {
            self.advanced_fields(ui);
        });
        if header.header_response.clicked() {
            if let Some(session) = &mut self.state.session {
                session.advanced_open = !open;
            }
        }
    }

    fn advanced_fields(&mut self, ui: &mut egui::Ui) {
        let mut preview = false;
        let mut select_calibration = None;
        let mut detect = false;
        let mut refresh = false;
        let detecting = self.state.is_detecting();
        let Some(session) = &mut self.state.session else { return };
        let export = &self.state.export;

        field_label(ui, "Calibration source");
        let choices: Vec<(String, usize)> =
            session.clip.choices.iter().enumerate().map(|(index, choice)| (choice.label().to_owned(), index)).collect();
        let mut choice = session.choice;
        let details = session.clip.calibration_details.join("\n");
        let response = ui.scope(|ui| combo(ui, "calibration_source", &mut choice, &choices));
        if !details.is_empty() {
            response.response.on_hover_text(details);
        }
        if response.inner {
            select_calibration = Some(choice);
        }

        ui.columns(2, |columns| {
            field_label(&mut columns[0], "Projection");
            let (enabled, tooltip) = session.projection_picker(export);
            let mut projection = session.projection;
            let picker = columns[0].add_enabled_ui(enabled, |ui| combo(ui, "projection", &mut projection, &PROJECTION_MODES));
            picker.response.on_hover_text(tooltip).on_disabled_hover_text(tooltip);
            if picker.inner {
                session.projection = projection;
                preview = true;
            }
            field_label(&mut columns[1], "Lens mask");
            let mask = columns[1].scope(|ui| combo(ui, "lens_mask", &mut session.lens_mask, &LENS_MASK_MODES));
            mask.response.on_hover_text("Choose how the image fades at the lens edge");
            preview |= mask.inner;
        });

        let single = session.is_single_fisheye();
        ui.horizontal(|ui| {
            if !single {
                preview |= ui.checkbox(&mut session.swap_eyes, "Swap eyes").changed();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let label = if single { "Detect circle" } else { "Detect circles" };
                if ui.add_enabled(!session.clip.is_cinema_raw && !detecting, egui::Button::new(label)).clicked() {
                    detect = true;
                }
            });
        });

        ui.add_space(12.0);
        heading(ui, "Manual horizon");
        for angle in &mut session.horizon {
            preview |= angle_editor(ui, angle);
        }
        if ui.button("Reset manual horizon").clicked() {
            session.reset_horizon();
            preview = true;
        }

        ui.add_space(12.0);
        heading(ui, "Eye positions");
        let circle_size_editable = session.projection == doublefish_core::api::ProjectionMode::Fast;
        eye_editor(ui, &mut session.left_eye, circle_size_editable);
        if !single {
            ui.add_space(8.0);
            eye_editor(ui, &mut session.right_eye, circle_size_editable);
        }
        if ui.button("Refresh eye adjustments").clicked() {
            refresh = true;
        }

        if let Some(index) = select_calibration {
            self.state.select_calibration(index);
        } else if preview {
            self.state.schedule_preview();
        }
        if detect {
            self.state.detect_circles();
        }
        if refresh {
            self.state.render_preview_now();
        }
    }

    fn colour_tab(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Colour transform");
        let mut preview = false;
        // A CRM clip offers only the transform that fits its developed colour (`UpdateColourChoices`).
        let colours = crate::raw_development::colour_choices(&self.state);
        if combo(ui, "colour_transform", &mut self.state.colour.choice, &colours) {
            preview = true;
        }
        if self.state.colour.choice == ColourChoice::CustomCubeLut {
            ui.add_space(4.0);
            let label = ui.label(RichText::new("LUT file").color(MUTED));
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Browse…").clicked() {
                        let file = rfd::FileDialog::new().set_title("Open a .cube LUT").add_filter("3D LUT files", &["cube"]).pick_file();
                        if let Some(file) = file {
                            self.state.colour.lut_path = file.to_string_lossy().into_owned();
                            preview = true;
                        }
                    }
                    preview |= text_field(ui, &mut self.state.colour.lut_path).labelled_by(label.id).changed();
                });
            });
        }
        ui.add_space(4.0);
        preview |= ui.checkbox(&mut self.state.colour.apply_to_preview, "Apply to preview").changed();
        if ui.checkbox(&mut self.state.colour.apply_to_export, "Apply to export").changed() {
            self.state.export_notice = None;
        }
        stereo_ui::eye_colour(ui, &mut self.state);
        if preview {
            self.state.schedule_preview();
        }
    }

    fn export_summary_action(ui: &mut egui::Ui, summary: RichText, action: &str) -> bool {
        let summary_width = egui::WidgetText::from(summary.clone())
            .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body)
            .size()
            .x
            .ceil();
        let action_width = button_label_width(ui, action) + 2.0 * ui.spacing().button_padding.x;
        let fits_inline = summary_width + ui.spacing().item_spacing.x + action_width <= ui.available_width();
        let label = egui::Label::new(summary).wrap();
        let action_button = |ui: &mut egui::Ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.button(action).clicked()).inner
        };
        if fits_inline {
            ui.horizontal(|ui| {
                ui.add(label);
                action_button(ui)
            }).inner
        } else {
            ui.add(label);
            ui.horizontal(action_button).inner
        }
    }

    fn export_tab(&mut self, ui: &mut egui::Ui) {
        let actions_frame = Frame::new().inner_margin(Margin { top: 8, ..Margin::ZERO });
        egui::Panel::bottom("export_actions").frame(actions_frame).show_separator_line(true).show(ui, |ui| {
            let raw_label = crate::raw_ui::output_colour_label(&self.state);
            let mut summary = self.state.colour.export_summary(self.state.session.as_ref().map(|session| &session.clip), raw_label.as_deref());
            summary.push_str(stereo_ui::export_summary(&self.state));
            if Self::export_summary_action(ui, RichText::new(summary), "Change colour…") {
                self.state.tab = EditorTab::Colour;
            }
            if let Some(notice) = self.state.export_notice.clone() {
                Frame::new().fill(NOTICE_FILL).corner_radius(CornerRadius::same(4)).inner_margin(Margin::same(8)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(egui::Label::new(RichText::new(notice).color(NOTICE_TEXT).size(12.0)).wrap());
                });
            }
            let trim = self.state.session.as_ref().and_then(|session| {
                session.trim_summary().map(|(_, range)| (range, session.has_trim()))
            });
            if let Some((range, has_trim)) = trim {
                let range = RichText::new(range).color(ACCENT).strong();
                if has_trim {
                    if Self::export_summary_action(ui, range, "Use full clip") {
                        self.state.clear_trim();
                    }
                } else {
                    ui.add(egui::Label::new(range).wrap());
                }
            }
            ui.horizontal(|ui| {
                if self.state.stereo.matching {
                    ui.disable();
                }
                crate::batch_ui::batch_button(ui, &mut self.state);
                let label = self.state.queue_action();
                let button = egui::Button::new(RichText::new(label).color(Color32::from_rgb(0x11, 0x29, 0x23)).strong()).fill(ACCENT);
                if ui.add_sized([ui.available_width(), 36.0], button).on_disabled_hover_text(crate::stereo::MATCH_PENDING).clicked() {
                    self.state.queue_export();
                }
            });
        });

        egui::CentralPanel::default().frame(Frame::new()).show(ui, |ui| {
            ScrollArea::vertical().id_salt("export_tab").auto_shrink([false, false]).show(ui, |ui| {
                let (effects, changed) = export_fields(ui, &mut self.state.export);
                if changed {
                    self.state.export_panel_changed(effects);
                }
                let is_video = self.state.session.as_ref().is_some_and(|session| !session.clip.media.is_still_image);
                if is_video {
                    ui.add_space(6.0);
                    egui::CollapsingHeader::new("Trim times").id_salt("trim_times").show(ui, |ui| {
                        let mut edited = false;
                        if let Some(session) = &mut self.state.session {
                            ui.columns(2, |columns| {
                                field_label(&mut columns[0], "Start (seconds)");
                                edited |= text_field(&mut columns[0], &mut session.trim_start).changed();
                                field_label(&mut columns[1], "End (seconds)");
                                edited |= text_field(&mut columns[1], &mut session.trim_end).changed();
                            });
                        }
                        if edited {
                            self.state.pause_playback();
                            self.state.export_notice = None;
                        }
                    });
                }
            });
        });
    }

    // ---- dialogs and the check run ---------------------------------------------------------

    fn draw_dialogs(&mut self, ctx: &egui::Context) {
        if let Some(question) = self.state.pending_export.as_ref().and_then(|pending| pending.questions.first()).cloned() {
            if let Some(answer) = confirm_dialog(ctx, &question) {
                self.state.answer_export_question(answer);
            }
        } else if let Some(question) = self.state.close_question.clone() {
            if let Some(answer) = confirm_dialog(ctx, &question) {
                self.state.answer_close_question(answer);
            }
        } else {
            crate::ffmpeg_setup::dialog(ctx, &mut self.state);
        }
        crate::batch_ui::batch_dialog(ctx, &mut self.state);
    }

    /// `--screenshot` and `--exit-after`: lets a script look at the real window and close it.
    fn drive_check_run(&mut self, ctx: &egui::Context) {
        if self.options.screenshot.is_none() && self.options.exit_after.is_none() {
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(100));
        let elapsed = self.started.elapsed().as_secs_f64();

        if let Some(path) = self.options.screenshot.clone() {
            let settled = self.state.status == "Preview ready"
                || self.state.preview_hint.as_deref() == Some("No preview available")
                || (self.options.open.is_empty() && elapsed > 1.5);
            let limit = self.options.exit_after.unwrap_or(60.0);
            // A CRM clip switches to its RAW Dev tab when it opens: `--tab` is applied again
            // once the clip is on screen, and drawn before the picture is taken.
            if settled && !self.screenshot_requested {
                if let Some(tab) = self.options.tab.take() {
                    if self.state.tab != tab && self.state.editor_enabled() {
                        self.state.tab = tab;
                        self.frames = 0;
                        return;
                    }
                }
            }
            if !self.screenshot_requested && self.frames > 5 && (settled || elapsed > limit) {
                // One more frame so that the uploaded preview texture is on screen.
                self.screenshot_requested = true;
                let slot = self.screenshot.clone();
                let repaint = ctx.clone();
                ctx.request_screenshot(move |image| {
                    if let Ok(mut slot) = slot.lock() {
                        *slot = Some(image);
                    }
                    repaint.request_repaint();
                });
            }
            let shot = self.screenshot.lock().ok().and_then(|mut slot| slot.take());
            if let Some(image) = shot {
                let picture = crate::preview::Picture::from_display(&image);
                match crate::preview::encode_png(&picture).and_then(|png| std::fs::write(&path, png).map_err(|error| error.to_string())) {
                    Ok(()) => println!("screenshot: {} × {} -> {path} (status: {})", picture.width, picture.height, self.state.status),
                    Err(error) => eprintln!("screenshot failed: {error}"),
                }
                self.options.screenshot = None;
                self.options.exit_after = Some(0.0);
            }
            return;
        }
        if self.options.exit_after.is_some_and(|limit| elapsed >= limit) {
            self.options.exit_after = None;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

/// A Yes/No question in front of the window. `Some(answer)` once answered.
fn confirm_dialog(ctx: &egui::Context, question: &Confirmation) -> Option<bool> {
    let mut answer = None;
    egui::Modal::new(egui::Id::unique("confirm_dialog")).show(ctx, |ui| {
        ui.set_max_width(460.0);
        heading(ui, &question.title);
        ui.add_space(4.0);
        ui.add(egui::Label::new(&question.message).wrap());
        ui.add_space(10.0);
        // The default button of the WPF message box: Yes for "Exports in progress", No for the others.
        let default_yes = question.kind == crate::app::ConfirmKind::CloseWithExports;
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let no = if default_yes { ui.button("No") } else { primary_button(ui, "No") };
            if no.clicked() || ui.input(|input| input.key_pressed(Key::Escape)) {
                answer = Some(false);
            }
            let yes = if default_yes { primary_button(ui, "Yes") } else { ui.button("Yes") };
            if yes.clicked() {
                answer = Some(true);
            }
            if answer.is_none() && ui.input(|input| input.key_pressed(Key::Enter)) {
                answer = Some(default_yes);
            }
        });
    });
    answer
}

/// `AngleEditor`: axis label, slider, text box and Reset. True when the angle was edited.
fn angle_editor(ui: &mut egui::Ui, angle: &mut AngleField) -> bool {
    let mut edited = false;
    ui.horizontal(|ui| {
        let control_height = ui.spacing().interact_size.y;
        let axis = ui.add_sized([46.0, control_height], egui::Label::new(angle.axis));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Reset").on_hover_text(format!("Reset {}", angle.axis)).clicked() {
                angle.reset();
                edited = true;
            }
            let value = TextEdit::singleline(&mut angle.text)
                .desired_width(58.0)
                .min_size(Vec2::new(0.0, control_height))
                .align(egui::Align2::LEFT_CENTER);
            if ui.add(value).labelled_by(axis.id).changed() {
                angle.text_changed();
                edited = true;
            }
            ui.spacing_mut().slider_width = ui.available_width().max(40.0);
            let slider = egui::Slider::new(&mut angle.slider, AngleField::MINIMUM..=AngleField::MAXIMUM).step_by(0.1).show_value(false);
            if ui.add(slider).labelled_by(axis.id).changed() {
                angle.slider_changed();
                edited = true;
            }
        });
    });
    edited
}

/// `EyeEditor`.
fn eye_editor(ui: &mut egui::Ui, eye: &mut EyeFields, circle_size_editable: bool) {
    ui.label(RichText::new(&eye.name).strong());
    let name = eye.name.clone();
    egui::Grid::new(("eye_editor", name)).num_columns(4).spacing([6.0, 4.0]).show(ui, |ui| {
        let field = |ui: &mut egui::Ui, label: &str, text: &mut String, enabled: bool| {
            ui.label(RichText::new(label).color(MUTED).size(12.0));
            ui.add_enabled(enabled, TextEdit::singleline(text).desired_width(64.0));
        };
        field(ui, "Center X (px)", &mut eye.center_x, true);
        field(ui, "Center Y (px)", &mut eye.center_y, true);
        ui.end_row();
        field(ui, "Radius (px)", &mut eye.radius, circle_size_editable);
        field(ui, "FOV °", &mut eye.fov, circle_size_editable);
        ui.end_row();
        field(ui, "Yaw °", &mut eye.yaw, true);
        field(ui, "Pitch °", &mut eye.pitch, true);
        ui.end_row();
        field(ui, "Roll °", &mut eye.roll, true);
        ui.end_row();
    });
}

/// `ExportPanel.xaml`. Returns what the change asks of the window, and whether anything changed.
pub fn export_fields(ui: &mut egui::Ui, export: &mut panel::ExportPanelState) -> (PanelEffects, bool) {
    let mut effects = PanelEffects::default();
    let mut changed = false;
    let merge = |effects: &mut PanelEffects, more: PanelEffects| {
        effects.video_projection_changed |= more.video_projection_changed;
        effects.still_projection_changed |= more.still_projection_changed;
        effects.editing_preset_changed |= more.editing_preset_changed;
    };
    let is_still = export.is_still_image();
    let small_heading = |ui: &mut egui::Ui, text: &str| {
        ui.label(RichText::new(text).size(15.0).strong());
    };

    if !is_still {
        small_heading(ui, "Video");
        field_label(ui, "Export preset");
        let mut preset = export.preset;
        if combo(ui, "export_preset", &mut preset, &panel::VIDEO_PRESETS) {
            merge(&mut effects, export.apply_video_preset(preset));
            changed = true;
        }
        field_label(ui, "VR format");
        let mut layout = export.video_layout;
        if combo(ui, "video_layout", &mut layout, &export.video_layout_options()) {
            merge(&mut effects, export.set_video_layout(layout));
            changed = true;
        }
        if export.video_layout.is_theater() {
            field_label(ui, "Crop per eye");
            let mut crop = export.video_crop;
            if combo(ui, "video_theater_crop", &mut crop, &panel::VIDEO_THEATER_CROPS) {
                merge(&mut effects, export.set_video_crop(crop));
                changed = true;
            }
            if export.video_layout == VideoOutputLayout::StereoTheater && export.codec != VideoCodec::DpxSequence {
                field_label(ui, "Display mode");
                let picker = ui.scope(|ui| combo(ui, "theater_mode", &mut export.theater_mode, &panel::THEATER_MODES));
                picker.response.on_hover_text("Mode 2 keeps the 16:9 per-eye raster and marks the packed frame for a 16:9 display.");
                changed |= picker.inner;
            }
        }
    } else {
        small_heading(ui, "JPEG photo");
        field_label(ui, "VR format");
        let mut format = export.still_format;
        if combo(ui, "still_layout", &mut format, &export.still_layout_options()) {
            merge(&mut effects, export.set_still_format(format));
            changed = true;
        }
        if matches!(export.still_format, StillFormat::Theater | StillFormat::MonoTheater) {
            field_label(ui, "Crop per eye");
            let crop_changed = if export.still_format == StillFormat::Theater {
                combo(ui, "still_theater_crop", &mut export.still_theater_crop, &panel::STILL_THEATER_CROPS)
            } else {
                combo(ui, "still_mono_crop", &mut export.still_mono_crop, &panel::VIDEO_THEATER_CROPS)
            };
            if crop_changed {
                effects.still_projection_changed = true;
                changed = true;
            }
        }
    }

    field_label(ui, "Output resolution");
    let sizes = export.size_options();
    changed |= combo(ui, "output_size", &mut export.size_option, &sizes);
    if export.size_option == panel::CUSTOM_SIZE {
        changed |= text_field(ui, &mut export.custom_eye_size).changed();
    }
    ui.add(egui::Label::new(RichText::new(export.dimensions_text()).color(ACCENT)).wrap());
    let summaries = export.encoding_summaries();
    if let Some((format, _)) = &summaries {
        ui.add(egui::Label::new(RichText::new(format).color(MUTED)).wrap());
    }
    if export.editing_preset_notice {
        ui.add(
            egui::Label::new(
                RichText::new("The 8K NVIDIA editing preset is unavailable for this clip. Previous export settings restored.").color(MUTED),
            )
            .wrap(),
        );
    }

    if is_still {
        field_label(ui, "Image quality");
        ui.horizontal(|ui| {
            ui.spacing_mut().slider_width = (ui.available_width() - 40.0).max(60.0);
            changed |= ui.add(egui::Slider::new(&mut export.still_quality, 1..=10)).changed();
        });
    }

    ui.add_space(8.0);
    small_heading(ui, "Destination");
    field_label(ui, export.destination_name_label());
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let extension = export.extension_label();
            if !extension.is_empty() {
                muted(ui, extension);
            }
            changed |= text_field(ui, &mut export.output_name).changed();
        });
    });
    field_label(ui, "Output folder");
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Browse…").clicked() {
                let mut dialog = rfd::FileDialog::new().set_title("Choose an export folder");
                if std::path::Path::new(export.output_folder.trim()).is_dir() {
                    dialog = dialog.set_directory(export.output_folder.trim());
                }
                if let Some(folder) = dialog.pick_folder() {
                    export.output_folder = folder.to_string_lossy().into_owned();
                    changed = true;
                }
            }
            changed |= text_field(ui, &mut export.output_folder).changed();
        });
    });

    if is_still {
        return (effects, changed);
    }

    ui.add_space(8.0);
    let open = export.encoding_expanded;
    let header = egui::CollapsingHeader::new("Advanced encoding").id_salt("advanced_encoding").open(Some(open)).show(ui, |ui| {
        if let Some((_, encoding)) = &summaries {
            ui.add(egui::Label::new(RichText::new(encoding).color(MUTED)).wrap());
        }
        field_label(ui, "Video encoder");
        let mut codec = export.codec;
        if combo(ui, "video_encoder", &mut codec, &panel::CODECS) {
            export.set_codec(codec, true);
            changed = true;
        }
        let (pro_res, dpx) = (export.codec == VideoCodec::ProRes422HQ, export.codec == VideoCodec::DpxSequence);
        let hevc = matches!(export.codec, VideoCodec::H265 | VideoCodec::H265Nvenc);
        if !dpx {
            field_label(ui, "File container");
            changed |= ui.add_enabled_ui(!pro_res, |ui| combo(ui, "file_container", &mut export.container, &panel::CONTAINERS)).inner;
        }
        ui.columns(2, |columns| {
            if !pro_res {
                field_label(&mut columns[0], "Bit depth");
                let enabled = !hevc || !export.hevc444;
                let options = export.depth_options();
                changed |= columns[0].add_enabled_ui(enabled, |ui| combo(ui, "bit_depth", &mut export.depth, options)).inner;
            }
            if !pro_res && !dpx {
                field_label(&mut columns[1], "Encoder speed");
                changed |= combo(&mut columns[1], "encoder_speed", &mut export.speed, &panel::SPEEDS);
            }
        });
        if hevc {
            changed |= ui.checkbox(&mut export.hevc444, "4:4:4 chroma (10-bit)").changed();
        }
        if !pro_res && !dpx {
            field_label(ui, "Rate control");
            changed |= combo(ui, "rate_control", &mut export.rate_control, &panel::RATES);
            if export.rate_control == RateControlMode::TargetBitrate {
                field_label(ui, "Video bitrate (kbps)");
                changed |= text_field(ui, &mut export.bitrate_text).changed();
            } else {
                field_label(ui, "Quality (0–51, lower is higher quality)");
                changed |= text_field(ui, &mut export.quality_text).changed();
            }
        }
        if export.media().is_some_and(|media| media.has_audio) {
            field_label(ui, "Audio");
            let options = export.audio_options();
            changed |= combo(ui, "audio_handling", &mut export.audio, options);
            if export.uses_aac() {
                field_label(ui, "AAC bitrate (kbps)");
                changed |= text_field(ui, &mut export.audio_bitrate_text).changed();
            }
        }
        if export.video_layout != VideoOutputLayout::MonoTheater && !dpx {
            let label = export.metadata_label();
            changed |= ui.checkbox(&mut export.write_metadata, label).changed();
        }
        if export.neural_upscale_offered() {
            ui.add_space(4.0);
            changed |= ui
                .checkbox(&mut export.use_neural_upscale, "Neural 2× upscaling")
                .on_hover_text("Uses ArtCNN C4F16 by default. Requires FFmpeg with libplacebo and Vulkan.")
                .changed();
            ui.add_enabled_ui(export.use_neural_upscale, |ui| {
                egui::CollapsingHeader::new("Custom shader").id_salt("custom_shader").show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("Browse…").clicked() {
                                let file = rfd::FileDialog::new()
                                    .set_title("Choose a neural upscaling shader")
                                    .add_filter("mpv shaders (*.glsl, *.hook)", &["glsl", "hook"])
                                    .pick_file();
                                if let Some(file) = file {
                                    export.neural_shader_path = file.to_string_lossy().into_owned();
                                    changed = true;
                                }
                            }
                            changed |= text_field(ui, &mut export.neural_shader_path)
                                .on_hover_text("Leave the filename empty to use ArtCNN C4F16.")
                                .changed();
                        });
                    });
                });
            });
        }
        if export.supports_editing_preset() {
            ui.add_space(4.0);
            let label = if export.is_editing_preset_active() { "Undo 8K NVIDIA editing preset" } else { "8K NVIDIA editing preset" };
            if ui.button(label).on_hover_text("Use 10-bit 4:4:4 HEVC at 2,000 Mbps with 192 kbps AAC.").clicked() {
                merge(&mut effects, export.toggle_nvidia_editing_preset());
                changed = true;
            }
        }
    });
    if header.header_response.clicked() {
        export.encoding_expanded = !open;
    }
    if changed {
        export.refresh_preset();
    }
    (effects, changed)
}
