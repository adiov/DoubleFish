//! Stereo correspondence inspection on the frame and geometry used by the alignment solver.

use std::sync::Arc;

use doublefish_core::api::{FactoryLensModel, SourcePixel, ViewerEye};
use doublefish_core::corrections::alignment_inspection::AlignmentInspection;
use eframe::egui::{self, Color32, Mesh, Pos2, Rect, Stroke, TextureHandle, Vec2, pos2, vec2};

const EYES: [ViewerEye; 2] = [ViewerEye::Left, ViewerEye::Right];
const LEFT: Color32 = Color32::from_rgb(255, 104, 100);
const RIGHT: Color32 = Color32::from_rgb(78, 223, 229);

struct Frame {
    capture: Arc<AlignmentInspection>,
    models: [FactoryLensModel; 2],
    prepared: Option<Prepared>,
}

struct Prepared {
    _texture: TextureHandle,
    /// Factory and fitted geometry, each with a mesh for the left and right eye.
    meshes: [[Mesh; 2]; 2],
    /// The same detector points in each geometry's rectified eye images.
    points: Vec<[[Pos2; 2]; 2]>,
}

pub struct AlignmentInspector {
    frame: Option<Frame>,
    open: bool,
    after: bool,
    selected: usize,
    zoom: f32,
    overlay: bool,
}

impl Default for AlignmentInspector {
    fn default() -> Self {
        Self { frame: None, open: false, after: true, selected: 0, zoom: 8.0, overlay: false }
    }
}

impl AlignmentInspector {
    pub fn replace(&mut self, capture: Arc<AlignmentInspection>, factory: FactoryLensModel, corrected: FactoryLensModel) {
        self.frame = Some(Frame { capture, models: [factory, corrected], prepared: None });
        self.selected = 0;
    }

    pub fn open(&mut self) -> bool {
        self.open = self.frame.is_some();
        self.open
    }

    pub fn show(&mut self, ui: &mut egui::Ui) {
        if !self.open {
            return;
        }
        let Some(frame) = &mut self.frame else { return };
        let view = frame.prepared.get_or_insert_with(|| prepare(ui.ctx(), &frame.capture, &frame.models));
        let mut open = true;
        let screen_rect = ui.ctx().content_rect();
        let initial_size = vec2((screen_rect.width() - 48.0).clamp(200.0, 660.0), (screen_rect.height() - 64.0).clamp(180.0, 690.0));
        egui::Window::new("Stereo alignment inspector").open(&mut open).default_size(initial_size)
            .pivot(egui::Align2::CENTER_CENTER).default_pos(screen_rect.center()).vscroll(true).show(ui.ctx(), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Analysis frame {}  ·  {} of {} matches in view",
                    frame.capture.source_frame + 1, view.points.len(), frame.capture.matches.len()));
                ui.separator();
                ui.selectable_value(&mut self.after, false, "Before alignment");
                ui.selectable_value(&mut self.after, true, "After alignment");
            });
            let stage = usize::from(self.after);
            if view.points.is_empty() {
                ui.label("The matched points fall outside the shared forward view.");
                return;
            }

            ui.label("Select a matching detail in either eye.");
            let width = ((ui.available_width() - ui.spacing().item_spacing.x) * 0.5).clamp(50.0, 420.0);
            ui.horizontal(|ui| {
                for (eye, (label, color)) in [("Left eye", LEFT), ("Right eye", RIGHT)].into_iter().enumerate() {
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.colored_label(color, label);
                        let (rect, response) = ui.allocate_exact_size(Vec2::splat(width), egui::Sense::click());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 0, Color32::BLACK);
                        draw_eye(&painter, &view.meshes[stage][eye], rect, pos2(0.5, 0.5), 1.0, Color32::WHITE);
                        let mut nearest = None;
                        let mut distance = 15.0;
                        let click = response.interact_pointer_pos().filter(|_| response.clicked());
                        for (i, states) in view.points.iter().enumerate() {
                            let at = screen(rect, states[stage][eye], pos2(0.5, 0.5), 1.0);
                            painter.circle_stroke(at, 2.8, Stroke::new(1.0, color));
                            if let Some(pointer) = click {
                                let d = at.distance(pointer);
                                if d < distance {
                                    distance = d;
                                    nearest = Some(i);
                                }
                            }
                        }
                        if let Some(i) = nearest {
                            self.selected = i;
                        }
                        let at = screen(rect, view.points[self.selected][stage][eye], pos2(0.5, 0.5), 1.0);
                        painter.circle_stroke(at, 6.5, Stroke::new(2.0, Color32::WHITE));
                    });
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui.button("Previous").clicked() {
                    self.selected = (self.selected + view.points.len() - 1) % view.points.len();
                }
                if ui.button("Next").clicked() {
                    self.selected = (self.selected + 1) % view.points.len();
                }
                ui.label(format!("Detail {} of {}", self.selected + 1, view.points.len()));
                ui.separator();
                ui.add(egui::Slider::new(&mut self.zoom, 2.0..=32.0).logarithmic(true).suffix("×").text("Detail zoom"));
            });
            let points = &view.points[self.selected];
            let offset = |stage: usize| (points[stage][0].y - points[stage][1].y).abs() * 180.0;
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Vertical separation   Before {:.2}°   ·   After {:.2}°", offset(0), offset(1)));
                ui.checkbox(&mut self.overlay, "Red/cyan overlay").on_hover_text(
                    "Superimpose the magnified details. Each eye follows the matched point horizontally, with a shared vertical center and zoom.",
                );
            });
            let pair = points[stage];
            // Compensate for horizontal stereo disparity so that the guide isolates vertical alignment.
            let centers = [pair[0], pos2(pair[1].x, pair[0].y)];
            let size = vec2(width, width * 0.53);
            ui.horizontal(|ui| {
                let panels = if self.overlay { 1 } else { 2 };
                for panel in 0..panels {
                    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 0, Color32::BLACK);
                    for eye in 0..2 {
                        if !self.overlay && eye != panel {
                            continue;
                        }
                        let tint = if !self.overlay {
                            Color32::WHITE
                        } else if eye == 0 {
                            Color32::RED
                        } else {
                            Color32::from_rgba_premultiplied(0, 255, 255, 0)
                        };
                        draw_eye(&painter, &view.meshes[stage][eye], rect, centers[eye], self.zoom, tint);
                    }
                    painter.hline(rect.x_range(), rect.center().y, Stroke::new(1.0, Color32::from_white_alpha(120)));
                    for eye in 0..2 {
                        if self.overlay || eye == panel {
                            let at = screen(rect, pair[eye], centers[eye], self.zoom);
                            painter.circle_stroke(at, if eye == 0 { 4.0 } else { 6.0 }, Stroke::new(1.3, [LEFT, RIGHT][eye]));
                        }
                    }
                }
            });
        });
        self.open = open;
    }
}

fn prepare(ctx: &egui::Context, capture: &AlignmentInspection, models: &[FactoryLensModel; 2]) -> Prepared {
    let texture = ctx.load_texture(
        "alignment-analysis-frame",
        egui::ColorImage::from_gray([capture.width, capture.height], &capture.gray),
        egui::TextureOptions::LINEAR,
    );
    let meshes = std::array::from_fn(|stage| EYES.map(|eye| eye_mesh(&models[stage], eye, texture.id())));
    let mut points = Vec::new();
    for pair in &capture.matches {
        let projected = |stage: usize| Some([
            rectified_point(&models[stage], ViewerEye::Left, pair[0])?,
            rectified_point(&models[stage], ViewerEye::Right, pair[1])?,
        ]);
        if let (Some(before), Some(after)) = (projected(0), projected(1)) {
            points.push([before, after]);
        }
    }
    Prepared { _texture: texture, meshes, points }
}

/// Rotate about the stereo baseline for the vertical axis. Correctly aligned scene points at any
/// depth share a row in these coordinates, even when they have real horizontal disparity.
fn rectified_point(model: &FactoryLensModel, eye: ViewerEye, point: SourcePixel) -> Option<Pos2> {
    let (lon, lat) = model.try_unproject_from_source(eye, point.x_pixels, point.y_pixels)?;
    let (lon, lat) = (lon.to_radians(), lat.to_radians());
    let x = (lat.cos() * lon.sin()).clamp(-1.0, 1.0).asin().to_degrees();
    let y = lat.sin().atan2(lat.cos() * lon.cos()).to_degrees();
    let point = pos2((0.5 + x / 180.0) as f32, (0.5 - y / 180.0) as f32);
    ((0.0..=1.0).contains(&point.x) && (0.0..=1.0).contains(&point.y)).then_some(point)
}

fn source_point(model: &FactoryLensModel, eye: ViewerEye, x: f64, y: f64) -> SourcePixel {
    let h = ((x - 0.5) * 180.0).to_radians();
    let v = ((0.5 - y) * 180.0).to_radians();
    let lon = h.sin().atan2(h.cos() * v.cos()).to_degrees();
    let lat = (h.cos() * v.sin()).clamp(-1.0, 1.0).asin().to_degrees();
    model.project_to_source(eye, lon, lat)
}

fn eye_mesh(model: &FactoryLensModel, eye: ViewerEye, texture: egui::TextureId) -> Mesh {
    const CELLS: u32 = 64;
    let mut mesh = Mesh::with_texture(texture);
    let mut valid = Vec::new();
    for row in 0..=CELLS {
        for column in 0..=CELLS {
            let x = f64::from(column) / f64::from(CELLS);
            let y = f64::from(row) / f64::from(CELLS);
            let source = source_point(model, eye, x, y);
            valid.push(source.field_angle_degrees <= model.fov_degrees * 0.5 && model.is_inside_frame(source));
            let uv = pos2((source.x_pixels / f64::from(model.frame_width_pixels)) as f32,
                (source.y_pixels / f64::from(model.frame_height_pixels)) as f32);
            mesh.vertices.push(egui::epaint::Vertex { pos: pos2(x as f32, y as f32), uv, color: Color32::WHITE });
        }
    }
    for row in 0..CELLS {
        for column in 0..CELLS {
            let i = row * (CELLS + 1) + column;
            let below = i + CELLS + 1;
            for triangle in [[i, i + 1, below], [below, i + 1, below + 1]] {
                if triangle.iter().all(|index| valid[*index as usize]) {
                    mesh.indices.extend(triangle);
                }
            }
        }
    }
    mesh
}

fn screen(rect: Rect, point: Pos2, center: Pos2, zoom: f32) -> Pos2 {
    rect.center() + (point - center) * (rect.width() * zoom)
}

fn draw_eye(painter: &egui::Painter, mesh: &Mesh, rect: Rect, center: Pos2, zoom: f32, tint: Color32) {
    let mut mesh = mesh.clone();
    for vertex in &mut mesh.vertices {
        vertex.pos = screen(rect, vertex.pos, center, zoom);
        vertex.color = tint;
    }
    painter.add(egui::Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    use super::*;
    use doublefish_core::api::CalibrationSource;

    #[test]
    fn a_matched_feature_round_trips_at_the_same_position_as_the_rendered_picture() {
        let mut model = FactoryLensModel::default();
        model.source = CalibrationSource::ClipMetadata;
        model.frame_width_pixels = 4000;
        model.frame_height_pixels = 2000;
        model.fov_degrees = 180.0;
        model.left_eye.center_x_pixels = 3000.0;
        model.left_eye.center_y_pixels = 1000.0;
        model.left_eye.radius_90_pixels = 950.0;
        model.left_eye.magnify_horizontal = 1.0;
        model.left_eye.magnify_vertical = 1.0;
        model.left_eye.roll_degrees = -1.5;
        model.right_eye = model.left_eye;
        model.right_eye.center_x_pixels = 1000.0;
        for eye in EYES {
            for (x, y) in [(0.5, 0.5), (0.3, 0.65), (0.7, 0.25)] {
                let p = source_point(&model, eye, x, y);
                let shown = rectified_point(&model, eye, p).unwrap();
                assert!(shown.distance(pos2(x as f32, y as f32)) < 0.0001);
            }
        }
    }
}
