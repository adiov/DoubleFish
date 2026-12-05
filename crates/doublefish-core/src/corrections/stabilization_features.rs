//! Port of src/DoubleFish.Core/Corrections/StabilizationFeatures.cs.
//!
//! Image-only R5 C feature input from full-resolution linear luma.

use std::sync::Arc;

use super::parallel::{self, SharedSlice};
use super::{parallax_descriptor, parallax_detector, Error, Result};
use crate::CancellationToken;

const BASE_HEIGHT: i32 = 2160;
pub(crate) const GRID_COLUMNS: i32 = 45;
pub(crate) const GRID_ROWS: i32 = 18;
pub(crate) const POINTS_PER_CELL: i32 = 8;
const MINIMUM_RESPONSE: f32 = 1000.0;
const PREPARED_IMAGE_BORDER: i32 = 18;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Feature {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) response: i32,
    pub(crate) cell: i32,
    pub(crate) descriptor: u128,
}

/// The features of one lens image. The C# record struct holds an array reference, so copies
/// share the features; here they are behind `Arc` for the same reason (the tracking history
/// keeps several frames).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Eye {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) features: Arc<[Feature]>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stereo {
    pub(crate) sensor_right: Eye,
    pub(crate) sensor_left: Eye,
}

/// (MarginX, MarginY, CellWidth, CellHeight)
pub(crate) fn grid(width: i32, height: i32) -> (i32, i32, i32, i32) {
    let margin_x = width / 5;
    let margin_y = height / 4;
    (margin_x, margin_y, (width - 2 * margin_x) / GRID_COLUMNS, (height - margin_y - height / 5) / GRID_ROWS)
}

pub(crate) fn extract(luma: &[f32], stride: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Stereo> {
    Error::throw_if_negative_or_zero(i64::from(stride), "stride")?;
    Error::throw_if_negative_or_zero(i64::from(height), "height")?;
    if stride % 2 != 0 || luma.len() as i64 != i64::from(stride) * i64::from(height) {
        return Err(Error::argument("Expected two equally sized lens images in a single packed luma plane.", "luma"));
    }

    let scale = 1.max(height / BASE_HEIGHT);
    if scale > 2 || height % scale != 0 || stride / 2 % scale != 0 {
        return Err(Error::argument("The verified camera geometry requires whole pixels in the resized eyes.", "luma"));
    }

    let width = stride / 2 / scale;
    let resized_height = height / scale;
    let right = extract_eye(
        &layout_eye(luma, stride, height, stride / 2, scale, cancellation_token)?,
        width,
        resized_height,
        cancellation_token,
    )?;
    let left = extract_eye(
        &layout_eye(luma, stride, height, 0, scale, cancellation_token)?,
        width,
        resized_height,
        cancellation_token,
    )?;
    Ok(Stereo { sensor_right: right, sensor_left: left })
}

pub(crate) fn extract_eye(luma: &[f32], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Eye> {
    let (margin_x, margin_y, cell_width, cell_height) = grid(width, height);
    if margin_x < PREPARED_IMAGE_BORDER
        || margin_y < PREPARED_IMAGE_BORDER
        || height / 5 < PREPARED_IMAGE_BORDER
        || cell_width == 0
        || cell_height == 0
        || luma.len() as i64 != i64::from(width) * i64::from(height)
    {
        return Err(Error::argument("The lens image must contain a complete RENO feature grid.", "luma"));
    }

    let (detection, comparison) = parallax_descriptor::prepare_stabilization_images(
        luma,
        width,
        height,
        margin_x,
        margin_y,
        cell_width * GRID_COLUMNS,
        cell_height * GRID_ROWS,
        cancellation_token,
    )?;
    let points = parallax_detector::find(
        &detection,
        width,
        0,
        parallax_detector::Grid {
            margin_x,
            margin_y,
            cell_width,
            cell_height,
            across: GRID_COLUMNS,
            down: GRID_ROWS,
        },
        cancellation_token,
        POINTS_PER_CELL,
        MINIMUM_RESPONSE,
        true,
    )?;
    let features = parallel::map_range(0, points.len() as i32, cancellation_token, |i| {
        let point = points[i as usize];
        let descriptor = parallax_descriptor::describe_stabilization(&comparison, width, point.x, point.y);
        Ok(Feature { x: point.x, y: point.y, response: point.response, cell: point.cell, descriptor })
    })?;
    Ok(Eye { width, height, features: features.into() })
}

pub(crate) fn layout_eye(
    plane: &[f32],
    stride: i32,
    height: i32,
    start_x: i32,
    scale: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<f32>> {
    let width = stride / 2 / scale;
    let resized_height = height / scale;
    let mut eye = vec![0.0_f32; width.checked_mul(resized_height).ok_or(Error::Overflow)?.max(0) as usize];
    let shared = SharedSlice::new(&mut eye);
    parallel::for_range(0, resized_height, cancellation_token, |row| {
        let mut input = (row * scale * stride + start_x) as usize;
        // SAFETY: every row writes only its own `width` elements.
        let output = unsafe { shared.part((row * width) as usize, width as usize) };
        if scale == 1 {
            output.copy_from_slice(&plane[input..input + width as usize]);
            return Ok(());
        }

        let stride = stride as usize;
        for value in output {
            *value = (plane[input + 1] + plane[input] + plane[input + stride] + plane[input + stride + 1]) * 0.25;
            input += 2;
        }

        Ok(())
    })?;
    Ok(eye)
}
