//! A rectilinear, movable view of the same projected preview texture used in the editor.
//! Turning the camera only changes the display shader, so playback can continue uninterrupted.

use eframe::{egui, egui_wgpu};

use crate::app::AppState;

const SHADER: &str = include_str!("lookaround.wgsl");
const MIN_FOV: f32 = 25.0;
const MAX_FOV: f32 = 110.0;

struct Camera {
    yaw: f32,
    pitch: f32,
    vertical_fov: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { yaw: 0.0, pitch: 0.0, vertical_fov: 75.0 }
    }
}

impl Camera {
    fn tan_half_fov(&self) -> f32 {
        (0.5 * self.vertical_fov.to_radians()).tan()
    }

    fn turn(&mut self, drag: egui::Vec2, height: f32, extended: bool) {
        let scale = 2.0 * self.tan_half_fov() / height;
        self.yaw -= (drag.x * scale).atan().to_degrees();
        self.pitch = (self.pitch + (drag.y * scale).atan().to_degrees()).clamp(-90.0, 90.0);
        self.yaw = if extended {
            (self.yaw + 180.0).rem_euclid(360.0) - 180.0
        } else {
            self.yaw.clamp(-90.0, 90.0)
        };
    }

    fn zoom(&mut self, wheel: f32) {
        self.vertical_fov = (self.vertical_fov * (-wheel * 0.002).exp()).clamp(MIN_FOV, MAX_FOV);
    }

    fn uniform(&self, aspect: f32, eye_width: f32, eye_start: f32) -> [f32; 12] {
        let (sy, cy) = self.yaw.to_radians().sin_cos();
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        let vertical = self.tan_half_fov();
        let horizontal = aspect * vertical;
        [
            cy * horizontal, 0.0, -sy * horizontal, eye_width,
            -sy * sp * vertical, cp * vertical, -cy * sp * vertical, eye_start,
            sy * cp, sp, cy * cp, 0.0,
        ]
    }
}

/// Spherical coverage and available eyes for the selected output. The preview
/// itself always carries the recorded front hemisphere, before output packing.
pub(crate) fn spherical_layout(state: &AppState) -> Option<(bool, bool)> {
    state.session.as_ref()?.spherical_layout(&state.view, &state.export)
}

/// A square preview is a single eye. The 2:1 raster already has the viewer's
/// left and right eyes in order, even when the source lens swaps optical paths.
fn eye_window([width, height]: [usize; 2], right: bool) -> Option<(f32, f32)> {
    if width == 0 || height == 0 {
        None
    } else if width == height {
        Some((1.0, 0.0))
    } else if width == 2 * height {
        Some((0.5, if right { 0.5 } else { 0.0 }))
    } else {
        None
    }
}

pub struct LookAround {
    enabled: bool,
    camera: Camera,
    right_eye: bool,
    render_state: Option<egui_wgpu::RenderState>,
    projection: Option<Projection>,
}

impl LookAround {
    pub fn new(render_state: Option<egui_wgpu::RenderState>) -> Self {
        Self { enabled: false, camera: Camera::default(), right_eye: false, render_state, projection: None }
    }

    pub fn active(&self, state: &AppState) -> bool {
        self.enabled && self.render_state.is_some() && spherical_layout(state).is_some()
    }

    pub fn disable(&mut self) {
        self.enabled = false;
    }

    pub fn controls(&mut self, ui: &mut egui::Ui, state: &AppState) {
        let Some((stereo, _)) = spherical_layout(state) else { return };
        if self.render_state.is_none() {
            return;
        }
        ui.toggle_value(&mut self.enabled, "Look around")
            .on_hover_text("Drag to look around the projected scene. Scroll to change the field of view.");
        if self.enabled {
            ui.menu_button("View", |ui| {
                if stereo {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.right_eye, false, "Left eye");
                        ui.selectable_value(&mut self.right_eye, true, "Right eye");
                    });
                }
                ui.add(egui::Slider::new(&mut self.camera.vertical_fov, MIN_FOV..=MAX_FOV).text("Vertical field of view").suffix("°"));
                if ui.button("Reset view").clicked() {
                    self.camera = Camera::default();
                    ui.close();
                }
            });
        }
    }

    pub fn paint(&mut self, ui: &mut egui::Ui, texture: &egui::TextureHandle, state: &AppState) {
        let Some((stereo, extended)) = spherical_layout(state) else { return };
        let Some((eye_width, eye_start)) = eye_window(texture.size(), stereo && self.right_eye) else { return };
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        if rect.width() < 1.0 || rect.height() < 1.0 {
            return;
        }
        if response.double_clicked() {
            self.camera = Camera::default();
        }
        self.camera.turn(response.drag_delta(), rect.height(), extended);
        if response.hovered() {
            self.camera.zoom(ui.input(|input| input.smooth_scroll_delta().y));
        }
        let cursor = if response.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab };
        response.on_hover_cursor(cursor);

        let Some(renderer) = &self.render_state else { return };
        // A newly allocated egui texture is uploaded after this UI pass. A same-size
        // frame update writes into the existing texture before our draw callback.
        let frame = renderer.renderer.read().texture(&texture.id()).and_then(|entry| entry.texture.clone());
        let Some(frame) = frame else {
            ui.ctx().request_repaint();
            return;
        };
        let projection = self.projection.get_or_insert_with(|| Projection::new(renderer));
        let params = self.camera.uniform(rect.width() / rect.height(), eye_width, eye_start);
        let bytes = params.map(f32::to_ne_bytes);
        renderer.queue.write_buffer(&projection.uniform, 0, bytes.as_flattened());
        let image_view = frame.create_view(&wgpu::TextureViewDescriptor::default());
        // Only the callback owns the frame-specific binding. Closing a clip or changing
        // preview size releases its texture as soon as the last draw has finished.
        let binding = renderer.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Look-around frame"),
            layout: &projection.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&image_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&projection.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: projection.uniform.as_entire_binding() },
            ],
        });
        let draw = Draw { pipeline: projection.pipeline.clone(), binding };
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, draw));
    }
}

struct Projection {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
}

impl Projection {
    fn new(renderer: &egui_wgpu::RenderState) -> Self {
        let device = &renderer.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Look-around projection"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let fragment = if renderer.target_format.is_srgb() { "fragment_srgb" } else { "fragment" };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Look-around projection"),
            layout: None,
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vertex"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(renderer.target_format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Look-around camera"),
            size: std::mem::size_of::<[f32; 12]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, sampler, uniform }
    }
}

struct Draw {
    pipeline: wgpu::RenderPipeline,
    binding: wgpu::BindGroup,
}

impl egui_wgpu::CallbackTrait for Draw {
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        _resources: &egui_wgpu::CallbackResources,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.binding, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_camera_axes_and_eye_coordinates() {
        let view = Camera { yaw: 45.0, pitch: 30.0, vertical_fov: 90.0 }.uniform(2.0, 0.5, 0.5);
        let [x, y, z] = [view[8], view[9], view[10]];
        assert!((x.atan2(z).to_degrees() - 45.0).abs() < 0.001);
        assert!((y.asin().to_degrees() - 30.0).abs() < 0.001);
        assert_eq!((view[3], view[7]), (0.5, 0.5));
        assert_eq!(eye_window([1000, 500], true), Some((0.5, 0.5)));
        assert_eq!(eye_window([1000, 500], false), Some((0.5, 0.0)));
        assert_eq!(eye_window([640, 640], true), Some((1.0, 0.0)));
        assert_eq!(eye_window([1920, 1080], false), None);
    }

    #[test]
    fn pan_and_zoom_respect_the_selected_coverage() {
        let mut camera = Camera::default();
        for _ in 0..10 {
            camera.turn(egui::vec2(-50.0, 50.0), 200.0, false);
        }
        assert_eq!((camera.yaw, camera.pitch), (90.0, 90.0));
        camera.turn(egui::vec2(-20.0, 0.0), 200.0, true);
        assert!(camera.yaw > 90.0);
        camera.zoom(5000.0);
        assert_eq!(camera.vertical_fov, MIN_FOV);
        camera.zoom(-5000.0);
        assert_eq!(camera.vertical_fov, MAX_FOV);
    }

    #[test]
    fn projection_shader_validates() {
        use wgpu::naga::{front::wgsl, valid};
        let module = wgsl::parse_str(SHADER).unwrap();
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::default()).validate(&module).unwrap();
    }
}
