//! Port of src/DoubleFish.Core/Remap/RemapMapBuilder.cs.
//!
//! Builds the remap map of one eye ([`RemapPlan`]) by evaluating the exact mapping
//! ([`RemapEyeMapper`]) at the centre of every output pixel and packing the results.
//!
//! The work is split by output row over the thread pool (rayon). Each row is independent of the
//! others and of the number of threads, so the map is the same whatever the degree of parallelism.

use super::output_eye_geometry;
use super::parallel;
use super::remap_eye_mapper::RemapEyeMapper;
use super::remap_eye_request::RemapEyeRequest;
use super::remap_plan::{RemapPlan, RemapRow};
use super::remap_sample::RemapSample;
use super::theater_geometry::TheaterGeometry;
use super::Result;
use crate::projection::view_direction::angles;
use crate::support::cmath;
use crate::CancellationToken;

/// Builds the map for one eye.
///
/// `max_degree_of_parallelism` is the largest number of threads to use; 0 or less = as many as
/// the thread pool gives. The token stops the build between rows
/// ([`super::Error::OperationCanceled`]). Fails with [`super::Error::Argument`] when the request
/// is not usable (see [`RemapEyeMapper::new`]).
pub fn build(
    request: &RemapEyeRequest,
    max_degree_of_parallelism: i32,
    cancellation_token: &CancellationToken,
) -> Result<RemapPlan> {
    let mapper = RemapEyeMapper::new(request)?;
    let size = request.output_eye_size_pixels;

    // Longitude depends only on the column: its sine and cosine are shared by all rows.
    let (sin_longitude, cos_longitude) = longitude_tables(size);

    let pool = parallel::thread_pool(max_degree_of_parallelism)?;
    let rows = parallel::map_rows(size as usize, pool.as_ref(), cancellation_token, |row| {
        build_row(&mapper, row as i32, &sin_longitude, &cos_longitude)
    })?;

    Ok(RemapPlan::new(
        request.eye,
        size,
        request.lens_model.frame_width_pixels,
        request.lens_model.frame_height_pixels,
        rows,
    ))
}

/// The sine and cosine of the longitude of every column of an eye of `size` pixels.
pub(crate) fn longitude_tables(size: i32) -> (Vec<f64>, Vec<f64>) {
    let count = size.max(0) as usize;
    let mut sin_longitude = vec![0.0; count];
    let mut cos_longitude = vec![0.0; count];
    for column in 0..count {
        let longitude = angles::to_radians(output_eye_geometry::longitude_degrees(column as f64, size));
        sin_longitude[column] = cmath::sin(longitude);
        cos_longitude[column] = cmath::cos(longitude);
    }

    (sin_longitude, cos_longitude)
}

/// Builds the map of one eye of a Theater picture.
pub fn build_theater(
    request: &RemapEyeRequest,
    theater: &TheaterGeometry,
    cancellation_token: &CancellationToken,
) -> Result<RemapPlan> {
    let mapper = RemapEyeMapper::new(request)?;
    let width = theater.width().max(0) as usize;
    let rows = parallel::map_rows(theater.height().max(0) as usize, None, cancellation_token, |row| {
        let mut scratch = vec![RemapSample::default(); width];
        let mut first_lit = width;
        let mut last_lit: Option<usize> = None;
        for (column, entry) in scratch.iter_mut().enumerate() {
            let position = theater.locate(&mapper, column, row as i32);
            let sample = if position.opacity > 0.0 { RemapSample::pack(&position)? } else { RemapSample::default() };
            *entry = sample;
            if sample.opacity_of_65535 != 0 {
                first_lit = first_lit.min(column);
                last_lit = Some(column);
            }
        }

        Ok(match last_lit {
            None => RemapRow::empty(),
            Some(last_lit) => RemapRow::new(first_lit as i32, scratch[first_lit..=last_lit].to_vec()),
        })
    })?;

    Ok(RemapPlan::new(
        request.eye,
        theater.width(),
        request.lens_model.frame_width_pixels,
        request.lens_model.frame_height_pixels,
        rows,
    ))
}

/// Computes one output row and returns its lit stretch (first to last pixel with non-zero opacity).
fn build_row(mapper: &RemapEyeMapper, row: i32, sin_longitude: &[f64], cos_longitude: &[f64]) -> Result<RemapRow> {
    let size = mapper.output_eye_size_pixels();
    let latitude = angles::to_radians(output_eye_geometry::latitude_degrees(f64::from(row), size));
    let sin_latitude = cmath::sin(latitude);
    let cos_latitude = cmath::cos(latitude);

    let mut scratch_row = vec![RemapSample::default(); size as usize];
    let mut first_lit: Option<usize> = None;
    let mut last_lit = 0;
    for (column, entry) in scratch_row.iter_mut().enumerate() {
        let position = mapper.locate_direction(sin_longitude[column], cos_longitude[column], sin_latitude, cos_latitude);

        // A black pixel needs no position; the default sample has opacity 0.
        let sample = if position.opacity > 0.0 { RemapSample::pack(&position)? } else { RemapSample::default() };
        *entry = sample;
        if sample.opacity_of_65535 != 0 {
            if first_lit.is_none() {
                first_lit = Some(column);
            }

            last_lit = column;
        }
    }

    Ok(match first_lit {
        None => RemapRow::empty(),
        Some(first_lit) => RemapRow::new(first_lit as i32, scratch_row[first_lit..=last_lit].to_vec()),
    })
}
