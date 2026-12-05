//! The clip list of the Media panel (`ClipBrowser` in `MainWindow.xaml`, with the handlers of
//! `MainWindow.Folder.cs` and `MainWindow.Library.cs`): the list view and the thumbnail view,
//! the selection, and its keyboard. The clips and the background reads are in `library.rs`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Frame, Id, Key, Layout, Margin, Modifiers, Rect, RichText,
    ScrollArea, Sense, Shape, Stroke, TextureHandle, TextureOptions, Vec2,
};

use crate::app::AppState;
use crate::library::{self, Thumbnail};
use crate::ui::{MUTED, TEXT};

const LIST_FILL: Color32 = Color32::from_rgb(0x11, 0x1C, 0x28);
const THUMBNAIL_WELL: Color32 = Color32::from_rgb(0x0C, 0x14, 0x1F);
const SELECTED_FILL: Color32 = Color32::from_rgb(0x28, 0x4A, 0x48);
const HOVER_FILL: Color32 = Color32::from_rgb(0x1B, 0x2B, 0x3A);
/// The height of `ThumbnailWell`.
const THUMBNAIL_HEIGHT: f32 = 93.0;

/// The thumbnails as textures, by clip path, for the list of clips they were made for.
#[derive(Default)]
struct ThumbnailTextures {
    generation: u64,
    textures: HashMap<String, TextureHandle>,
}

/// What the list keeps between frames.
#[derive(Clone, Default)]
struct BrowserMemory {
    textures: Arc<Mutex<ThumbnailTextures>>,
    /// The list was clicked last: the arrow keys move its selection.
    has_keyboard: bool,
    /// The height of a row, for Page Up and Page Down.
    row_height: f32,
}

/// The largest rectangle with the picture's shape inside `well`, centred (`Stretch="Uniform"`).
fn fit(well: Rect, size: Vec2) -> Rect {
    if size.x <= 0.0 || size.y <= 0.0 {
        return well;
    }
    let scale = (well.width() / size.x).min(well.height() / size.y);
    Rect::from_center_size(well.center(), size * scale)
}

/// The mark in a thumbnail well that has no picture (yet): two lens circles.
fn paint_placeholder(ui: &egui::Ui, well: Rect) {
    let stroke = Stroke::new(1.5, MUTED.gamma_multiply(0.45));
    for offset in [-8.0, 8.0] {
        ui.painter().circle_stroke(well.center() + Vec2::new(offset, 0.0), 9.0, stroke);
    }
}

pub fn view_switch(ui: &mut egui::Ui, compact: &mut bool) {
    let font = FontId::proportional(12.0);
    let height = 28.0;
    let padding = 4.0;
    let gap = 2.0;
    let margin = Margin::same(2);
    let segments = [("Thumbnails", false), ("List", true)].map(|(label, value)| {
        let text_width = ui.painter().layout_no_wrap(label.to_owned(), font.clone(), TEXT).size().x.ceil();
        (label, value, (text_width + 2.0 * padding).max(32.0))
    });
    let width = segments[0].2 + segments[1].2 + gap + margin.sum().x;
    if ui.available_size_before_wrap().x < width {
        ui.end_row();
    }
    ui.add_space((ui.available_size_before_wrap().x - width).floor().max(0.0));

    Frame::new().fill(LIST_FILL).corner_radius(CornerRadius::same(6)).inner_margin(margin).show(ui, |ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.spacing_mut().button_padding.x = padding;
        ui.spacing_mut().interact_size.y = height;
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            for (label, value, width) in segments {
                let selected = *compact == value;
                let label = RichText::new(label).font(font.clone()).color(if selected { TEXT } else { MUTED });
                if ui.add_sized([width, height], egui::Button::selectable(selected, label)).clicked() {
                    *compact = value;
                }
            }
        });
    });
}

pub fn clip_browser(ui: &mut egui::Ui, state: &mut AppState) {
    library::update_lens_filter(state);
    library::poll_status_after_load(state);
    crate::portable_ui::after_frame(state);

    let memory_id = Id::unique("clip_browser_memory");
    let mut memory = ui.data_mut(|data| data.get_temp_mut_or_default::<BrowserMemory>(memory_id).clone());
    let visible = state.library.visible();
    let compact = state.library.compact;
    let selected = state.library.selected.clone().map(|path| path.to_lowercase());
    let scroll_to_selected = std::mem::take(&mut state.library.scroll_to_selected);
    let mut open = None;
    let mut row_clicked = false;
    let mut on_screen: Vec<String> = Vec::new();

    let list = Frame::new().fill(LIST_FILL).inner_margin(Margin::same(2)).show(ui, |ui| {
        let Ok(mut cache) = memory.textures.lock() else { return };
        if cache.generation != state.library.generation {
            cache.generation = state.library.generation;
            cache.textures.clear();
        }
        // A picture the library dropped (least recently shown) gives its texture back.
        cache.textures.retain(|path, _| matches!(state.library.thumbnail(path), Some(Thumbnail::Ready(_))));

        ScrollArea::vertical().id_salt("clip_browser").auto_shrink([false, false]).show(ui, |ui| {
            for index in visible {
                let clip = &state.library.clips[index];
                let is_selected = selected.as_deref() == Some(clip.path.to_lowercase().as_str());
                let background = ui.painter().add(Shape::Noop);
                let row = Frame::new().inner_margin(Margin::same(6)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 2.0;
                    if !compact {
                        let (well, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), THUMBNAIL_HEIGHT), Sense::hover());
                        ui.painter().rect_filled(well, CornerRadius::same(5), THUMBNAIL_WELL);
                        if ui.is_rect_visible(well) {
                            on_screen.push(clip.path.clone());
                            if let Some(Thumbnail::Ready(picture)) = state.library.thumbnail(&clip.path) {
                                let texture = cache.textures.entry(clip.path.clone()).or_insert_with(|| {
                                    let image = ColorImage::from_rgb([picture.width, picture.height], &picture.rgb);
                                    ui.ctx().load_texture(format!("thumbnail:{}", clip.path), image, TextureOptions::LINEAR)
                                });
                                let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                                ui.painter().image(texture.id(), fit(well, texture.size_vec2()), uv, Color32::WHITE);
                            } else {
                                paint_placeholder(ui, well);
                            }
                        }
                        ui.add_space(3.0);
                    }
                    ui.add(egui::Label::new(RichText::new(&clip.name).size(12.0)).truncate().selectable(false));
                    if let Some(status) = &clip.stabilization_status {
                        ui.add(egui::Label::new(RichText::new(status).size(11.0).color(MUTED)).truncate().selectable(false));
                    }
                });
                memory.row_height = row.response.rect.height();
                let response = row.response.interact(Sense::click()).on_hover_text(&clip.path);
                if is_selected || response.hovered() {
                    let fill = if is_selected { SELECTED_FILL } else { HOVER_FILL };
                    ui.painter().set(background, Shape::rect_filled(response.rect, CornerRadius::same(3), fill));
                }
                if is_selected && scroll_to_selected {
                    response.scroll_to_me(None);
                }
                if response.clicked() {
                    row_clicked = true;
                    if !is_selected {
                        open = Some(clip.path.clone());
                    }
                }
            }
        });
    });

    // The keyboard belongs to the list from a click in it until a click elsewhere or until
    // another control takes the focus.
    let list_rect = list.response.rect;
    let pressed_elsewhere =
        ui.input(|input| input.pointer.any_pressed() && input.pointer.interact_pos().is_some_and(|position| !list_rect.contains(position)));
    if pressed_elsewhere || ui.memory(|memory| memory.focused().is_some()) {
        memory.has_keyboard = false;
    }
    // A field that had the focus gives it up later in this frame, on the same click.
    if row_clicked {
        memory.has_keyboard = true;
    }
    let mut step = None;
    if memory.has_keyboard && open.is_none() {
        let page = ((list_rect.height() / memory.row_height.max(1.0)).floor() as i64 - 1).max(1);
        ui.input_mut(|input| {
            for (key, movement) in [
                (Key::ArrowDown, (1, None)),
                (Key::ArrowUp, (-1, None)),
                (Key::PageDown, (page, None)),
                (Key::PageUp, (-page, None)),
                (Key::Home, (0, Some(false))),
                (Key::End, (0, Some(true))),
            ] {
                if input.consume_key(Modifiers::NONE, key) {
                    step = Some(movement);
                }
            }
        });
    }
    ui.data_mut(|data| data.insert_temp(memory_id, memory));

    library::request_thumbnails(state, &on_screen);
    if let Some(path) = open {
        library::select_clip(state, &path);
    } else if let Some((rows, edge)) = step {
        library::select_relative(state, rows, edge);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_keep_their_shape_inside_the_well() {
        let well = Rect::from_min_size(egui::pos2(10.0, 20.0), Vec2::new(200.0, 93.0));
        // A 2:1 dual-fisheye frame is as high as the well and centred.
        let close = |rect: Rect, width: f32, height: f32| {
            (rect.width() - width).abs() < 0.01 && (rect.height() - height).abs() < 0.01 && (rect.center() - well.center()).length() < 0.01
        };
        assert!(close(fit(well, Vec2::new(240.0, 120.0)), 186.0, 93.0));
        // A very wide strip is as wide as the well.
        assert!(close(fit(well, Vec2::new(400.0, 50.0)), 200.0, 25.0));
        assert_eq!(fit(well, Vec2::ZERO), well);
    }
}
