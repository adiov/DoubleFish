//! Bicubic sampling of premultiplied RGBA in a host's floating-point image.
//! Pixel coordinates start at the centre of the top-left pixel. A view borrows
//! its rows individually so it never needs access to a host's row padding.

use rayon::prelude::*;

use super::{BicubicKernel, Error, RemapPlan, RemapSample, Result};
use crate::CancellationToken;

fn packed_row_length(length: usize, width: usize, height: usize) -> Result<usize> {
    let row = width.checked_mul(4).ok_or(Error::Overflow)?;
    if width == 0 || height == 0 || row.checked_mul(height).ok_or(Error::Overflow)? != length {
        return Err(Error::argument("Expected a complete, nonempty RGBA image.", "pixels"));
    }
    Ok(row)
}

/// Read-only RGBA pixels in top-to-bottom row order.
pub struct FloatRgbaImage<'a> {
    rows: Vec<&'a [f32]>,
}

impl<'a> FloatRgbaImage<'a> {
    /// Borrow a tightly packed RGBA image with the top row first.
    pub fn from_slice(pixels: &'a [f32], width: usize, height: usize) -> Result<Self> {
        let length = packed_row_length(pixels.len(), width, height)?;
        Ok(Self {
            rows: pixels.chunks_exact(length).collect(),
        })
    }

    /// Borrow an image with a signed byte stride. A negative step means the top
    /// row is at the highest address.
    ///
    /// # Safety
    /// Dimensions must be positive. Each offset from `top_row` must fit in
    /// `isize` and stay in the same allocation. Every row must be aligned with
    /// `width * 4` initialized floats, valid for shared reads throughout `'a`.
    pub unsafe fn from_raw(top_row: *const f32, width: usize, height: usize, row_step_bytes: isize) -> Self {
        let rows = (0..height)
            .map(|y| {
                // SAFETY: Each row is readable for 'a by the constructor contract.
                unsafe { std::slice::from_raw_parts(top_row.byte_offset(y as isize * row_step_bytes), width * 4) }
            })
            .collect();
        Self { rows }
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.rows[0].len() / 4
    }

    /// Number of rows.
    pub fn height(&self) -> usize {
        self.rows.len()
    }

    /// Interleaved RGBA values of one row, without padding.
    pub fn row(&self, row_from_top: usize) -> &[f32] {
        self.rows[row_from_top]
    }
}

/// An exclusive RGBA view. Each output row can belong to a different worker.
pub struct FloatRgbaImageMut<'a> {
    rows: Vec<&'a mut [f32]>,
}

impl<'a> FloatRgbaImageMut<'a> {
    /// Borrow a tightly packed RGBA image with the top row first.
    pub fn from_slice(pixels: &'a mut [f32], width: usize, height: usize) -> Result<Self> {
        let length = packed_row_length(pixels.len(), width, height)?;
        Ok(Self {
            rows: pixels.chunks_exact_mut(length).collect(),
        })
    }

    /// Borrow an output image with a signed byte stride.
    ///
    /// # Safety
    /// The requirements of [`FloatRgbaImage::from_raw`] apply, except that
    /// the rows must be disjoint and exclusively writable throughout `'a`.
    pub unsafe fn from_raw(top_row: *mut f32, width: usize, height: usize, row_step_bytes: isize) -> Self {
        let rows = (0..height)
            .map(|y| {
                // SAFETY: The caller guarantees unique, non-overlapping rows for 'a.
                unsafe { std::slice::from_raw_parts_mut(top_row.byte_offset(y as isize * row_step_bytes), width * 4) }
            })
            .collect();
        Self { rows }
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.rows[0].len() / 4
    }

    /// Number of rows.
    pub fn height(&self) -> usize {
        self.rows.len()
    }

    /// Interleaved RGBA values of one row, without padding.
    pub fn row(&self, row_from_top: usize) -> &[f32] {
        self.rows[row_from_top]
    }

    /// Writable interleaved RGBA values of one row, without padding.
    pub fn row_mut(&mut self, row_from_top: usize) -> &mut [f32] {
        self.rows[row_from_top]
    }
}

/// Camera pixel indices map to host image positions `(ax * x + bx, ay * y + by)`.
/// The inclusive limits bound the delivered picture, excluding letterbox bars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceWindow {
    pub ax: f64,
    pub bx: f64,
    pub ay: f64,
    pub by: f64,
    pub first_column: i64,
    pub last_column: i64,
    pub first_row: i64,
    pub last_row: i64,
}

/// Top-left-origin image rectangle with exclusive right and bottom edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelRect {
    pub left: i64,
    pub top: i64,
    pub right: i64,
    pub bottom: i64,
}

#[inline]
fn weights(kernel: Option<&BicubicKernel>, phase: u8, fraction: f64) -> [f32; 4] {
    if let Some(kernel) = kernel {
        return kernel.weights_for_phase(phase as usize).try_into().unwrap();
    }
    [1.0 + fraction, fraction, 1.0 - fraction, 2.0 - fraction]
        .map(|distance| BicubicKernel::weight(distance, BicubicKernel::DEFAULT_SHARPNESS) as f32)
}

#[inline]
fn pixel(
    source: &FloatRgbaImage<'_>,
    window: &SourceWindow,
    kernel: Option<&BicubicKernel>,
    sample: &RemapSample,
) -> [f32; 4] {
    if sample.opacity_of_65535 == 0 {
        return [0.0; 4];
    }
    let x = window.ax * sample.x_pixel_index() + window.bx;
    let y = window.ay * sample.y_pixel_index() + window.by;
    // At an image edge, replicate the nearest valid tap. Positions beyond
    // the edge have no picture, even when the map has a nonzero opacity.
    if !(window.first_column as f64 - 0.5..=window.last_column as f64 + 0.5).contains(&x)
        || !(window.first_row as f64 - 0.5..=window.last_row as f64 + 0.5).contains(&y)
    {
        return [0.0; 4];
    }
    let column = x.floor() as i64;
    let row = y.floor() as i64;
    let wx = weights(kernel, sample.phase_x, x - column as f64);
    let wy = weights(kernel, sample.phase_y, y - row as f64);
    let columns = [-1, 0, 1, 2].map(|i| (column + i).clamp(window.first_column, window.last_column) as usize);
    let mut rgba = [0.0; 4];
    for (i, weight) in wy.into_iter().enumerate() {
        let source_y = (row + i as i64 - 1).clamp(window.first_row, window.last_row);
        let pixels = source.row(source_y as usize).as_chunks::<4>().0;
        let [a, b, c, d] = columns.map(|j| pixels[j]);
        for channel in 0..4 {
            let horizontal = wx[0] * a[channel] + wx[1] * b[channel] + wx[2] * c[channel] + wx[3] * d[channel];
            rgba[channel] += weight * horizontal;
        }
    }
    if sample.opacity_of_65535 != RemapSample::FULL_OPACITY {
        let opacity = sample.opacity_of_65535 as f32 / RemapSample::FULL_OPACITY as f32;
        rgba = rgba.map(|value| value * opacity);
    }
    rgba
}

/// Draw the plan's picture at `(left, top)` inside `clip`. Every pixel of the
/// intersection is written, including transparent pixels. Values stay in the
/// host's original range, with lens opacity applied to all four channels.
#[allow(clippy::too_many_arguments)]
pub fn sample_eye(
    plan: &RemapPlan,
    source: &FloatRgbaImage<'_>,
    window: &SourceWindow,
    output: &mut FloatRgbaImageMut<'_>,
    left: i64,
    top: i64,
    clip: &PixelRect,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    if cancellation_token.is_cancellation_requested() {
        return Err(Error::OperationCanceled);
    }
    let x0 = left.max(clip.left).max(0);
    let y0 = top.max(clip.top).max(0);
    let x1 = left
        .saturating_add(i64::from(plan.output_eye_size_pixels()))
        .min(clip.right)
        .min(output.width() as i64);
    let y1 = top
        .saturating_add(i64::from(plan.output_eye_height_pixels()))
        .min(clip.bottom)
        .min(output.height() as i64);
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }
    let window = SourceWindow {
        first_column: window.first_column.max(0),
        first_row: window.first_row.max(0),
        last_column: window.last_column.min(source.width() as i64 - 1),
        last_row: window.last_row.min(source.height() as i64 - 1),
        ..*window
    };
    let empty = window.first_column > window.last_column || window.first_row > window.last_row;
    // At unit scale with whole-pixel translation, phases index exactly the
    // same weight table as the integer frame resampler.
    let kernel = (window.ax == 1.0 && window.ay == 1.0 && window.bx.fract() == 0.0 && window.by.fract() == 0.0)
        .then(BicubicKernel::default_kernel);
    output.rows[y0 as usize..y1 as usize]
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(i, row)| {
            if cancellation_token.is_cancellation_requested() {
                return Err(Error::OperationCanceled);
            }
            let map = plan.get_row((y0 - top) as usize + i);
            let start = left + i64::from(map.first_column);
            let end = start + map.samples.len() as i64;
            let first = start.max(x0);
            let last = end.min(x1);
            if empty || first >= last {
                row[4 * x0 as usize..4 * x1 as usize].fill(0.0);
                return Ok(());
            }
            row[4 * x0 as usize..4 * first as usize].fill(0.0);
            row[4 * last as usize..4 * x1 as usize].fill(0.0);
            let output_pixels = row[4 * first as usize..4 * last as usize].as_chunks_mut::<4>().0;
            let samples = &map.samples[(first - start) as usize..(last - start) as usize];
            for (destination, sample) in output_pixels.iter_mut().zip(samples) {
                *destination = pixel(source, &window, kernel, sample);
            }
            Ok(())
        })
}

#[cfg(test)]
mod tests;
