//! The host supplies premultiplied RGBA pixels. Plans stay in camera space,
//! so the projection is independent of host scaling and frame offsets.
mod guide;
mod placement;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::ClipLink;
use crate::api::{Rotation, TheaterCrop, ViewerEye};
use crate::remap::float_rgba::{sample_eye, FloatRgbaImage, FloatRgbaImageMut, PixelRect};
use crate::remap::{precise_remap_requests, remap_map_builder, Error, RemapPlan, Result, TheaterGeometry};
use crate::CancellationToken;
use placement::{pixels, Placement};

/// Which part of the recording the host delivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StereoSource {
    BothEyes,
    OneEye(ViewerEye),
}
/// How the host places the recorded region inside the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputScaling {
    Fit,
    Fill,
    Crop,
    Stretch,
}
/// Requested output, before accounting for sources containing only one eye.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    SideBySide,
    Left,
    Right,
}

/// Frame size and bottom-left origin at full resolution, plus the actual pixel scale.
#[derive(Clone, Copy, Debug)]
pub struct HostFrame {
    pub frame_width: f64,
    pub frame_height: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub render_scale_x: f64,
    pub render_scale_y: f64,
}

/// OpenFX pixel coordinates, positive y up, top and right edges exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelBounds {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

/// All host-dependent decisions for this render.
#[derive(Clone, Copy, Debug)]
pub struct FrameSetup {
    pub host: HostFrame,
    pub source_bounds: PixelBounds,
    pub output_bounds: PixelBounds,
    pub render_window: PixelBounds,
    pub stereo_source: StereoSource,
    pub scaling: InputScaling,
    pub view: View,
    pub source_frame: i64,
}

/// Dimensions and timings for diagnostics. Placement is in the working image, top down.
#[derive(Clone, Debug, Default)]
pub struct RenderReport {
    pub eye_width: i32,
    pub eye_height: i32,
    pub left: i64,
    pub top: i64,
    pub frame_used: i64,
    pub frame_clamped: bool,
    pub plans_built: u32,
    pub draft: bool,
    pub plan_time: Duration,
    pub sample_time: Duration,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    eye: ViewerEye,
    width: i32,
    height: i32,
    theater: bool,
    rotation: Option<[u64; 3]>,
    mask: Option<[u64; 3]>,
}

fn bits(turn: Rotation) -> [u64; 3] {
    [
        turn.yaw_degrees.to_bits(),
        turn.pitch_degrees.to_bits(),
        turn.roll_degrees.to_bits(),
    ]
}

/// One immutable link and its bounded, per-eye LRU. A reload gets a new renderer.
pub struct FrameRenderer {
    link: Arc<ClipLink>,
    cache: Mutex<VecDeque<(Key, Arc<RemapPlan>)>>,
    budget: i64,
}

impl FrameRenderer {
    /// Allow up to six plans within the configured cache budget.
    pub fn new(link: Arc<ClipLink>) -> Self {
        let mb = std::env::var("DOUBLEFISH_LINK_PLAN_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .filter(|v| *v >= 0)
            .unwrap_or(1024);
        Self {
            link,
            cache: Mutex::new(VecDeque::new()),
            budget: mb.saturating_mul(1024 * 1024),
        }
    }

    /// The snapshot used for every frame until reload.
    pub fn link(&self) -> &ClipLink {
        &self.link
    }

    /// Free unused plans without interrupting renders in progress.
    pub fn purge(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn cached(&self, key: Key) -> Option<Arc<RemapPlan>> {
        let mut cache = self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = cache.iter().position(|(k, _)| *k == key)?;
        let (_, plan) = cache.remove(index)?;
        cache.push_front((key, Arc::clone(&plan)));
        Some(plan)
    }

    fn remember(&self, plans: Vec<(Key, Arc<RemapPlan>)>) {
        let mut cache = self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, plan) in plans {
            cache.retain(|(k, _)| *k != key);
            if plan.memory_bytes() <= self.budget {
                cache.push_front((key, plan));
            }
        }
        while cache.len() > 6 || cache.iter().map(|(_, p)| p.memory_bytes()).sum::<i64>() > self.budget {
            cache.pop_back();
        }
    }

    fn eyes(&self, setup: &FrameSetup) -> &'static [ViewerEye] {
        use ViewerEye::{Left, Right};
        if self.link.settings().is_single_fisheye {
            return &[Left];
        }
        match (setup.stereo_source, setup.view) {
            (StereoSource::OneEye(Left), _) | (StereoSource::BothEyes, View::Left) => &[Left],
            (StereoSource::OneEye(Right), _) | (StereoSource::BothEyes, View::Right) => &[Right],
            (StereoSource::BothEyes, View::SideBySide) => &[Left, Right],
        }
    }

    /// Draw a frame, writing exclusively within the host's render window.
    pub fn render(
        &self,
        setup: &FrameSetup,
        source: &FloatRgbaImage<'_>,
        output: &mut FloatRgbaImageMut<'_>,
        token: &CancellationToken,
    ) -> Result<RenderReport> {
        if token.is_cancellation_requested() {
            return Err(Error::OperationCanceled);
        }
        let clip = setup.validate(source, output)?;
        let window = Placement::new(&self.link, setup, setup.source_bounds)?.window;
        let h = setup.host;
        let scale = h.render_scale_x.max(h.render_scale_y);
        if (h.render_scale_x - h.render_scale_y).abs() <= scale * 1e-6 {
            return self.draw(setup, source, &window, output, clip, token);
        }

        // Resolve thumbnails can squash either axis. Make a uniformly scaled
        // working picture, then look up its nearest pixel at each host centre.
        let w = (h.frame_width * scale).round().max(1.0) as usize;
        let height = (h.frame_height * scale).round().max(1.0) as usize;
        if w > 32767 || height > 32767 || w * height > 64 * 1024 * 1024 {
            return Err(Error::Overflow);
        }
        let mut data = vec![0.0; w * height * 4];
        let mut draft = FloatRgbaImageMut::from_slice(&mut data, w, height)?;
        let bounds = PixelBounds {
            x1: 0,
            y1: 0,
            x2: w as i32,
            y2: height as i32,
        };
        let work = FrameSetup {
            host: HostFrame {
                origin_x: 0.0,
                origin_y: 0.0,
                render_scale_x: scale,
                render_scale_y: scale,
                ..h
            },
            output_bounds: bounds,
            render_window: bounds,
            ..*setup
        };
        let mut report = self.draw(&work, source, &window, &mut draft, bounds.clip(bounds), token)?;
        report.draft = true;
        let out = setup.output_bounds;
        for row in clip.top..clip.bottom {
            if token.is_cancellation_requested() {
                return Err(Error::OperationCanceled);
            }
            let y = ((h.origin_y + h.frame_height - (f64::from(out.y2) - row as f64 - 0.5) / h.render_scale_y) * scale)
                .floor() as i64;
            let target = output.row_mut(row as usize);
            for column in clip.left..clip.right {
                let x = (((f64::from(out.x1) + column as f64 + 0.5) / h.render_scale_x - h.origin_x) * scale).floor()
                    as i64;
                let pixel = &mut target[pixels(column, column + 1)];
                if (0..w as i64).contains(&x) && (0..height as i64).contains(&y) {
                    pixel.copy_from_slice(&draft.row(y as usize)[pixels(x, x + 1)]);
                } else {
                    pixel.fill(0.0);
                }
            }
        }
        Ok(report)
    }

    fn draw(
        &self,
        setup: &FrameSetup,
        source: &FloatRgbaImage<'_>,
        window: &crate::remap::float_rgba::SourceWindow,
        output: &mut FloatRgbaImageMut<'_>,
        clip: PixelRect,
        token: &CancellationToken,
    ) -> Result<RenderReport> {
        let eyes = self.eyes(setup);
        let placement = Placement::new(&self.link, setup, setup.output_bounds)?;
        let (width, height, left, top) = placement.block(&self.link, eyes.len() as i64);
        if width > 32767 || height > 32767 {
            return Err(Error::Overflow);
        }
        let mut report = RenderReport {
            eye_width: width,
            eye_height: height,
            left,
            top,
            frame_used: setup.source_frame,
            ..Default::default()
        };
        let settings = self.link.settings();
        let (turn, mask) = if let Some(path) = &settings.stabilization {
            let frame = setup
                .source_frame
                .clamp(path.first_source_frame(), path.last_source_frame());
            report.frame_used = frame;
            report.frame_clamped = frame != setup.source_frame;
            (Some(path.get_correction(frame)?), path.get_mask_correction(frame)?)
        } else {
            (None, None)
        };

        // Avoid a second full-frame write where sample_eye already writes all pixels.
        let block_end = left + eyes.len() as i64 * i64::from(width);
        for y in clip.top..clip.bottom {
            let row = output.row_mut(y as usize);
            if y < top || y >= top + i64::from(height) {
                row[pixels(clip.left, clip.right)].fill(0.0);
            } else {
                row[pixels(clip.left, left.clamp(clip.left, clip.right))].fill(0.0);
                row[pixels(block_end.clamp(clip.left, clip.right), clip.right)].fill(0.0);
            }
        }
        if width < 2 || height < 2 || clip.left == clip.right || clip.top == clip.bottom {
            return Ok(report);
        }

        let start = Instant::now();
        let camera = self.link.source();
        let theater = self.link.output().layout.is_theater();
        let requests =
            precise_remap_requests::create(settings, width, camera.width, camera.height, turn, mask, !theater)?;
        let mut plans = Vec::with_capacity(eyes.len());
        for &eye in eyes {
            let key = Key {
                eye,
                width,
                height,
                theater,
                rotation: turn.map(bits),
                mask: mask.map(bits),
            };
            let plan = if let Some(hit) = self.cached(key) {
                hit
            } else {
                let request = &requests[eye as usize];
                report.plans_built += 1;
                Arc::new(if theater {
                    let geometry = TheaterGeometry::new(
                        width,
                        height,
                        self.link.output().theater_crop == TheaterCrop::Uncropped,
                        &request.lens_model.lens_name,
                    );
                    remap_map_builder::build_theater(request, &geometry, token)?
                } else {
                    remap_map_builder::build(request, 0, token)?
                })
            };
            plans.push((key, plan));
        }
        report.plan_time = start.elapsed();
        let start = Instant::now();
        for (index, (_, plan)) in plans.iter().enumerate() {
            sample_eye(
                plan,
                source,
                window,
                output,
                left + index as i64 * i64::from(width),
                top,
                &clip,
                token,
            )?;
        }
        report.sample_time = start.elapsed();
        // Publish only after every eye has completed, never after cancellation.
        if token.is_cancellation_requested() {
            return Err(Error::OperationCanceled);
        }
        if report.plans_built != 0 {
            self.remember(plans);
        }
        Ok(report)
    }
}
