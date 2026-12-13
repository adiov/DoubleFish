//! Port of src/DoubleFish.Core/Remap/Rgb24PreviewMap.cs.
//!
//! Builds the unquantized coordinate raster for the RGB24 preview sampler.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use super::output_eye_geometry;
use super::precise_remap_requests;
use super::remap_eye_mapper::RemapEyeMapper;
use super::remap_eye_request::RemapEyeRequest;
use super::remap_map_builder::longitude_tables;
use super::rgb24_preview_sampler::Rgb24PreviewSample;
use super::theater_geometry::TheaterGeometry;
use super::{Error, Result};
use crate::api::ConversionSettings;
use crate::projection::view_direction::angles;
use crate::support::cmath;
use crate::CancellationToken;

const MAX_CACHED_SAMPLES: usize = 4096 * 2048;

struct CachedMap {
    left: RemapEyeRequest,
    right: Option<RemapEyeRequest>,
    theater: Option<(i32, bool)>,
    samples: Arc<Vec<Rgb24PreviewSample>>,
}

static LAST_STATIC_MAP: Mutex<Option<CachedMap>> = Mutex::new(None);

/// The map of both eyes for settings, an eye size and a source frame size.
pub fn build_for_settings(
    settings: &ConversionSettings,
    eye_size: i32,
    source_width: i32,
    source_height: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<Rgb24PreviewSample>> {
    let requests = precise_remap_requests::create(settings, eye_size, source_width, source_height, None, None, true)?;
    build(&requests, None, cancellation_token, false, None, 0, None)
}

/// The map of one or two requests, taken from a one-entry cache when the last call asked for the same.
pub fn get_or_build(
    requests: &[RemapEyeRequest],
    theater: Option<&TheaterGeometry>,
    cancellation_token: &CancellationToken,
) -> Result<Arc<Vec<Rgb24PreviewSample>>> {
    get_or_build_in(&LAST_STATIC_MAP, requests, theater, cancellation_token)
}

fn get_or_build_in(
    cache: &Mutex<Option<CachedMap>>,
    requests: &[RemapEyeRequest],
    theater: Option<&TheaterGeometry>,
    cancellation_token: &CancellationToken,
) -> Result<Arc<Vec<Rgb24PreviewSample>>> {
    if cancellation_token.is_cancellation_requested() {
        return Err(Error::OperationCanceled);
    }
    let left = requests.first().ok_or_else(|| Error::argument("At least one request is needed.", "requests"))?;
    let right = if requests.len() == 2 { Some(&requests[1]) } else { None };
    let theater_key = theater.map(|theater| (theater.height(), theater.circular()));
    {
        let cached = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cached.as_ref() {
            if cached.left == *left && cached.right.as_ref() == right && cached.theater == theater_key {
                return Ok(Arc::clone(&cached.samples));
            }
        }
    }

    let samples = Arc::new(build(requests, theater, cancellation_token, false, None, 0, None)?);
    if samples.len() <= MAX_CACHED_SAMPLES {
        *cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(CachedMap {
            left: left.clone(),
            right: right.cloned(),
            theater: theater_key,
            samples: Arc::clone(&samples),
        });
    }

    Ok(samples)
}

/// Builds the raster: one sample per output pixel, row by row, the eyes side by side.
///
/// - `keep_even_rows_only`: a half-height picture that keeps the even rows of the full one.
/// - `samples`: storage to reuse; it is used (and returned) when it has exactly the needed length.
/// - `first_row`, `row_count`: the stretch of rows to build; `None` = all from `first_row` on.
pub fn build(
    requests: &[RemapEyeRequest],
    theater: Option<&TheaterGeometry>,
    cancellation_token: &CancellationToken,
    keep_even_rows_only: bool,
    samples: Option<Vec<Rgb24PreviewSample>>,
    first_row: i32,
    row_count: Option<i32>,
) -> Result<Vec<Rgb24PreviewSample>> {
    let mappers = requests.iter().map(RemapEyeMapper::new).collect::<Result<Vec<_>>>()?;
    let first_mapper = mappers.first().ok_or_else(|| Error::argument("At least one request is needed.", "requests"))?;
    let eye_width = first_mapper.output_eye_size_pixels();
    let row_step = if keep_even_rows_only { 2 } else { 1 };
    let total_height = theater.map_or(eye_width, TheaterGeometry::height) / row_step;
    Error::throw_if_negative(i64::from(first_row), "firstRow")?;
    Error::throw_if_greater_than_or_equal(i64::from(first_row), i64::from(total_height), "firstRow")?;
    let height = row_count.unwrap_or(total_height - first_row);
    Error::throw_if_less_than(i64::from(height), 1, "height")?;
    Error::throw_if_greater_than(i64::from(height), i64::from(total_height - first_row), "height")?;
    let width = eye_width.checked_mul(mappers.len() as i32).ok_or(Error::Overflow)?;
    let count = width.checked_mul(height).ok_or(Error::Overflow)? as usize;
    let mut result = match samples {
        Some(samples) if samples.len() == count => samples,
        _ => vec![Rgb24PreviewSample::default(); count],
    };
    let (sine, cosine) = if theater.is_none() {
        longitude_tables(eye_width)
    } else {
        (vec![0.0; eye_width as usize], vec![0.0; eye_width as usize])
    };

    if cancellation_token.is_cancellation_requested() {
        return Err(Error::OperationCanceled);
    }

    let eye_width = eye_width as usize;
    result.par_chunks_mut(width as usize).enumerate().try_for_each(|(row, output_row)| {
        if cancellation_token.is_cancellation_requested() {
            return Err(Error::OperationCanceled);
        }

        // A half-height export retains rows on the original projection lattice.
        let projection_row = (first_row + row as i32) * row_step;
        let latitude = if theater.is_none() {
            angles::to_radians(output_eye_geometry::latitude_degrees(f64::from(projection_row), eye_width as i32))
        } else {
            0.0
        };
        let sin_latitude = cmath::sin(latitude);
        let cos_latitude = cmath::cos(latitude);
        for (eye, mapper) in mappers.iter().enumerate() {
            let offset = eye * eye_width;
            for column in 0..eye_width {
                let position = match theater {
                    Some(projection) => projection.locate(mapper, column, projection_row),
                    None => mapper.locate_direction(sine[column], cosine[column], sin_latitude, cos_latitude),
                };
                output_row[offset + column] = Rgb24PreviewSample::new(
                    (position.x_pixel_index + 0.5) as f32,
                    (position.y_pixel_index + 0.5) as f32,
                    position.opacity as f32,
                );
            }
        }

        Ok(())
    })?;
    Ok(result)
}

#[test]
fn quarter_preview_reuses_only_matching_geometry_and_honours_cancellation() {
    use crate::api::{LensMaskMode, MediaInfo, ProjectionMode};
    use crate::remap::tests::remap_test_support::{calibrated_settings, design_52mm};
    use crate::CancellationTokenSource;

    // Keep this test independent of other previews replacing the process-wide entry.
    let cache = Mutex::new(None);
    let token = CancellationToken::none();
    let source = MediaInfo { width: 8192, height: 4320, ..MediaInfo::default() };
    let mut settings = calibrated_settings(&source, &design_52mm(), ProjectionMode::Precise);
    settings.lens_mask = LensMaskMode::Feathered;
    let map = |settings: &ConversionSettings, token: &CancellationToken| {
        let requests = precise_remap_requests::create(settings, 64, 2048, 1080, None, None, true)?;
        get_or_build_in(&cache, &requests, None, token)
    };

    let first = map(&settings, &token).unwrap();
    assert_eq!(*first, build_for_settings(&settings, 64, 2048, 1080, &token).unwrap());
    assert!(Arc::ptr_eq(&first, &map(&settings.clone(), &token).unwrap()));
    let cancelled = CancellationTokenSource::new();
    cancelled.cancel();
    assert!(matches!(map(&settings, &cancelled.token()), Err(Error::OperationCanceled)));

    settings.lens_mask = LensMaskMode::Off;
    let changed = map(&settings, &token).unwrap();
    assert!(!Arc::ptr_eq(&first, &changed));
    assert_eq!(*changed, build_for_settings(&settings, 64, 2048, 1080, &token).unwrap());
}
