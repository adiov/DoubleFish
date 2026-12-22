//! Fit the recorded region into the canonical host frame. The two axes use
//! top-left coordinates from here on, including when host bounds are offset.

use super::*;
use crate::remap::float_rgba::SourceWindow;

#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub window: SourceWindow,
    pub center_x: f64,
    pub center_y: f64,
    pub half_width: f64,
    pub half_height: f64,
}

impl Placement {
    pub fn new(link: &ClipLink, setup: &FrameSetup, bounds: PixelBounds) -> Result<Self> {
        let h = setup.host;
        let (sw, sh) = (link.source().width as f64, link.source().height as f64);
        let (fw, fh) = (h.frame_width, h.frame_height);
        let (rx, ry) = (h.render_scale_x, h.render_scale_y);
        if ![fw, fh, rx, ry].into_iter().all(|n| n.is_finite() && n > 0.0)
            || ![h.origin_x * rx, h.origin_y * ry, fw * rx, fh * ry]
                .into_iter()
                .all(|n| n.is_finite() && n.abs() <= i32::MAX as f64)
        {
            return Err(Error::invalid_operation("Invalid host frame or render scale."));
        }
        let (start, width) = match setup.stereo_source {
            StereoSource::OneEye(eye) if !link.settings().is_single_fisheye => {
                let lens = link
                    .settings()
                    .get_lens_model_with_edits()
                    .ok_or_else(|| Error::invalid_operation("Missing lens."))?;
                let right = lens.eye_in_right_half_of_frame() == eye;
                (if right { sw / 2.0 } else { 0.0 }, sw / 2.0)
            }
            _ => (0.0, sw),
        };
        let (x, y) = (fw / width, fh / sh);
        let (sx, sy) = match setup.scaling {
            InputScaling::Fit => (x.min(y), x.min(y)),
            InputScaling::Fill => (x.max(y), x.max(y)),
            InputScaling::Crop => (1.0, 1.0),
            InputScaling::Stretch => (x, y),
        };
        let (ax, ay) = (sx * rx, sy * ry);
        let center_x = (h.origin_x + fw * 0.5) * rx - f64::from(bounds.x1);
        let center_y = f64::from(bounds.y2) - (h.origin_y + fh * 0.5) * ry;
        let half_width = fw.min(width * sx) * rx * 0.5;
        let half_height = fh.min(sh * sy) * ry * 0.5;
        let window = SourceWindow {
            ax,
            ay,
            bx: center_x + (0.5 - start - width * 0.5) * ax - 0.5,
            by: center_y + (0.5 - sh * 0.5) * ay - 0.5,
            first_column: ((center_x - half_width - 0.5).ceil() as i64).max(0),
            last_column: ((center_x + half_width - 0.5).floor() as i64).min(bounds.width() - 1),
            first_row: ((center_y - half_height - 0.5).ceil() as i64).max(0),
            last_row: ((center_y + half_height - 0.5).floor() as i64).min(bounds.height() - 1),
        };
        Ok(Self {
            window,
            center_x,
            center_y,
            half_width,
            half_height,
        })
    }

    pub fn block(&self, link: &ClipLink, eyes: i64) -> (i32, i32, i64, i64) {
        let left = (self.center_x - self.half_width).ceil();
        let top = (self.center_y - self.half_height).ceil();
        let available = (((self.center_x + self.half_width).floor() - left).max(0.0) as i64 / eyes) as i32;
        let height = ((self.center_y + self.half_height).floor() - top).max(0.0) as i32;
        let out = link.output();
        let mut w = available.min(height) & !1;
        let mut h = w;
        if out.layout.is_theater() && height >= 2 {
            let theater_height = |width| out.layout.get_dimensions(width, out.theater_crop).1;
            // Height is monotone, with even-pixel rounding. Search in pairs.
            let (mut low, mut high) = (0, available.min(32767) / 2);
            while low < high {
                let mid = (low + high + 1) / 2;
                if theater_height(mid * 2) <= height {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            w = low * 2;
            h = if w > 0 { theater_height(w) } else { 0 };
        }
        let x = (self.center_x - f64::from(w) * eyes as f64 / 2.0).floor() as i64;
        let y = (self.center_y - f64::from(h) / 2.0).floor() as i64;
        (w, h, x, y)
    }
}

impl PixelBounds {
    pub(super) fn width(self) -> i64 {
        i64::from(self.x2) - i64::from(self.x1)
    }
    pub(super) fn height(self) -> i64 {
        i64::from(self.y2) - i64::from(self.y1)
    }

    /// Convert a bottom-up host window to this image's row coordinates.
    pub fn clip(self, window: PixelBounds) -> PixelRect {
        let x = |v: i32| (i64::from(v) - i64::from(self.x1)).clamp(0, self.width().max(0));
        let y = |v: i32| (i64::from(self.y2) - i64::from(v)).clamp(0, self.height().max(0));
        PixelRect {
            left: x(window.x1),
            right: x(window.x2),
            top: y(window.y2),
            bottom: y(window.y1),
        }
    }
}

impl FrameSetup {
    pub(super) fn validate(&self, src: &FloatRgbaImage<'_>, dst: &FloatRgbaImageMut<'_>) -> Result<PixelRect> {
        if self.source_bounds.width() != src.width() as i64
            || self.source_bounds.height() != src.height() as i64
            || self.output_bounds.width() != dst.width() as i64
            || self.output_bounds.height() != dst.height() as i64
            || self.render_window.x1 > self.render_window.x2
            || self.render_window.y1 > self.render_window.y2
        {
            return Err(Error::invalid_operation("Invalid image bounds or render window."));
        }
        Ok(self.output_bounds.clip(self.render_window))
    }

    /// Copy the overlapping area in host coordinates, clearing any undelivered pixels.
    pub fn pass_through(&self, src: &FloatRgbaImage<'_>, dst: &mut FloatRgbaImageMut<'_>) -> Result<()> {
        let clip = self.validate(src, dst)?;
        let dx = i64::from(self.output_bounds.x1) - i64::from(self.source_bounds.x1);
        let dy = i64::from(self.source_bounds.y2) - i64::from(self.output_bounds.y2);
        let start = clip.left.max(-dx);
        let end = clip.right.min(src.width() as i64 - dx);
        for y in clip.top..clip.bottom {
            let row = dst.row_mut(y as usize);
            if start >= end || !(0..src.height() as i64).contains(&(y + dy)) {
                row[pixels(clip.left, clip.right)].fill(0.0);
            } else {
                row[pixels(clip.left, start)].fill(0.0);
                row[pixels(start, end)].copy_from_slice(&src.row((y + dy) as usize)[pixels(start + dx, end + dx)]);
                row[pixels(end, clip.right)].fill(0.0);
            }
        }
        Ok(())
    }
}

pub(super) fn pixels(first: i64, end: i64) -> std::ops::Range<usize> {
    (first as usize * 4)..(end as usize * 4)
}
