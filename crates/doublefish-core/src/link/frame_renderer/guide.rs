//! An unconverted picture annotated in host pixel coordinates.
use super::*;

impl FrameRenderer {
    /// Outline the delivered picture, lens circles and optical centres.
    pub fn draw_framing_guide(
        &self,
        setup: &FrameSetup,
        source: &FloatRgbaImage<'_>,
        output: &mut FloatRgbaImageMut<'_>,
    ) -> Result<()> {
        setup.pass_through(source, output)?;
        // Compute and round every guide position in source coordinates. This
        // keeps subpixel ties consistent when the destination is a small view.
        let p = Placement::new(&self.link, setup, setup.source_bounds)?;
        let clip = setup.output_bounds.clip(setup.render_window);
        let dx = i64::from(setup.output_bounds.x1) - i64::from(setup.source_bounds.x1);
        let dy = i64::from(setup.source_bounds.y2) - i64::from(setup.output_bounds.y2);
        let clip = PixelRect {
            left: clip.left + dx,
            right: clip.right + dx,
            top: clip.top + dy,
            bottom: clip.bottom + dy,
        };
        let lens = self
            .link
            .settings()
            .get_lens_model_with_edits()
            .ok_or_else(|| Error::invalid_operation("Missing lens."))?;
        // A host can supply a view of just the render window. The guide's
        // size and edges still belong to the full picture.
        let host_height = setup.host.frame_height * setup.host.render_scale_y;
        let thickness = ((host_height * 0.0015).round() as i64).max(1);
        let mut paint = |x: f64, y: f64, color: [f32; 4]| {
            if !x.is_finite() || !y.is_finite() || x.abs() > i32::MAX as f64 || y.abs() > i32::MAX as f64 {
                return;
            }
            let x = x.round() as i64 - thickness / 2;
            let y = y.round() as i64 - thickness / 2;
            for row in y.max(clip.top)..(y + thickness).min(clip.bottom) {
                for col in x.max(clip.left)..(x + thickness).min(clip.right) {
                    output.row_mut((row - dy) as usize)[pixels(col - dx, col - dx + 1)].copy_from_slice(&color);
                }
            }
        };
        let w = p.window;
        let edge = [1.0; 4];
        // Include strokes whose centre is just outside the requested window.
        for x in w.first_column.max(clip.left - thickness)..=w.last_column.min(clip.right + thickness) {
            paint(x as f64, w.first_row as f64, edge);
            paint(x as f64, w.last_row as f64, edge);
        }
        for y in w.first_row.max(clip.top - thickness)..=w.last_row.min(clip.bottom + thickness) {
            paint(w.first_column as f64, y as f64, edge);
            paint(w.last_column as f64, y as f64, edge);
        }
        for eye in [ViewerEye::Left, ViewerEye::Right] {
            if self.link.settings().is_single_fisheye {
                if eye == ViewerEye::Right {
                    continue;
                }
            } else if let StereoSource::OneEye(visible) = setup.stereo_source {
                if visible != eye {
                    continue;
                }
            }
            let optics = lens.get_eye(eye);
            let cx = (optics.center_x_pixels - 0.5) * w.ax + w.bx;
            let cy = (optics.center_y_pixels - 0.5) * w.ay + w.by;
            let radius = lens.image_radius_pixels(eye, lens.fov_degrees / 2.0);
            let rx = w.ax * radius * optics.magnify_horizontal;
            let ry = w.ay * radius * optics.magnify_vertical;
            let color = if eye == ViewerEye::Left {
                [0.0, 1.0, 0.8, 1.0]
            } else {
                [1.0, 0.35, 0.0, 1.0]
            };
            let steps = (rx.max(ry) * 8.0).clamp(64.0, 131072.0) as usize;
            for i in 0..steps {
                let (sine, cosine) = (std::f64::consts::TAU * i as f64 / steps as f64).sin_cos();
                paint(cx + rx * cosine, cy + ry * sine, color);
            }
            for d in -6 * thickness..=6 * thickness {
                paint(cx + d as f64, cy, color);
                paint(cx, cy + d as f64, color);
            }
        }
        Ok(())
    }
}
