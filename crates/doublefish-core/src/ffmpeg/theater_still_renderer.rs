//! Port of src/DoubleFish.Core/FFmpeg/TheaterStillRenderer.cs.
//!
//! Projects each eye into the rectilinear crop used by the still Theater layout.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::concurrency_limiter::ConcurrencyLimiter;
use super::precise_decode_size;
use super::precise_preview;
use super::still_image_exporter::StillImageLayout;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{ConversionSettings, FFmpegToolPaths, MediaInfo, TheaterCrop, VideoOutputLayout};
use crate::remap::{precise_remap_requests, rgb24_preview_sampler, RemapEyeMapper, Rgb24PreviewSample, TheaterGeometry};
use crate::{CancellationToken, TimeSpan};

fn render_slots() -> &'static ConcurrencyLimiter {
    static RENDER_SLOTS: OnceLock<ConcurrencyLimiter> = OnceLock::new();
    RENDER_SLOTS.get_or_init(|| ConcurrencyLimiter::new(2).expect("the limit is positive"))
}

pub(crate) fn is_theater(layout: StillImageLayout) -> bool {
    matches!(
        layout,
        StillImageLayout::Theater16x9 | StillImageLayout::Theater8x9 | StillImageLayout::TheaterUncropped | StillImageLayout::MonoTheater
    )
}

/// Width and height of the picture.
pub(crate) fn get_dimensions(eye_width: i32, layout: StillImageLayout, mono_crop: TheaterCrop) -> (i32, i32) {
    if layout == StillImageLayout::MonoTheater {
        VideoOutputLayout::MonoTheater.get_dimensions(eye_width, mono_crop)
    } else {
        (
            eye_width.wrapping_mul(2),
            1.max(if layout == StillImageLayout::Theater16x9 {
                eye_width.wrapping_mul(9) / 16
            } else {
                eye_width.wrapping_mul(9) / 8
            }),
        )
    }
}

/// Width, height and RGB24 rows of the Theater picture; all empty when the source gave no frame.
///
/// # Panics
/// When the settings carry no lens model (the C# dereferences it: `NullReferenceException`).
pub(crate) fn render(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    eye_width: i32,
    layout: StillImageLayout,
    mono_crop: TheaterCrop,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_slots().run(
        || {
            let (width, height) = get_dimensions(eye_width, layout, mono_crop);
            let circular = layout == StillImageLayout::TheaterUncropped
                || (layout == StillImageLayout::MonoTheater && mono_crop == TheaterCrop::Uncropped);
            let eye_size_180 = eye_width.max(height).wrapping_mul(2);
            let lens_model = settings.lens_model.as_ref().expect("a Theater still needs a lens model");
            let (source_width, source_height) = precise_decode_size::get_decode_size_pixels(source, lens_model, eye_size_180);
            let source_frame = precise_preview::decode_video_frame(
                tools,
                source,
                settings,
                TimeSpan::ZERO,
                source_width,
                source_height,
                cancellation_token,
            )?;
            if source_frame.is_empty() {
                return Ok((0, 0, Vec::new()));
            }

            let source_rgb = precise_preview::convert_planar_rgb16_to_rows8(&source_frame, source_width, source_height);
            let map = build_map(settings, source_width, source_height, width, eye_width, height, circular, cancellation_token)?;
            let output_bytes = width.checked_mul(height).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)?;
            let mut output = vec![0_u8; output_bytes as usize];
            rgb24_preview_sampler::resample(&source_rgb, source_width, source_height, &map, width, &mut output, cancellation_token, false)?;
            Ok((width, height, output))
        },
        cancellation_token,
    )?
}

#[allow(clippy::too_many_arguments)]
fn build_map(
    settings: &ConversionSettings,
    source_width: i32,
    source_height: i32,
    width: i32,
    eye_width: i32,
    height: i32,
    circular: bool,
    cancellation_token: &CancellationToken,
) -> Result<Vec<Rgb24PreviewSample>> {
    let mappers = precise_remap_requests::create(settings, eye_width, source_width, source_height, None, None, false)?
        .iter()
        .take((width / eye_width).max(0) as usize)
        .map(RemapEyeMapper::new)
        .collect::<crate::remap::Result<Vec<_>>>()?;
    let sample_count = width.checked_mul(height).ok_or(Error::Overflow)?;
    let mut samples = vec![Rgb24PreviewSample::new(0.0, 0.0, 0.0); sample_count as usize];
    let lens_model = settings.lens_model.as_ref().expect("a Theater still needs a lens model");
    let geometry = TheaterGeometry::new(eye_width, height, circular, &lens_model.lens_name);

    // `Parallel.For` with a cancelled token starts no row.
    throw_if_cancellation_requested(cancellation_token)?;
    let eye_width = eye_width as usize;
    if width > 0 {
        samples.par_chunks_mut(width as usize).enumerate().for_each(|(row, samples_of_row)| {
            for column in 0..eye_width {
                for (eye, mapper) in mappers.iter().enumerate() {
                    let point = geometry.locate(mapper, column, row as i32);
                    if point.opacity == 0.0 {
                        continue;
                    }

                    samples_of_row[eye * eye_width + column] = Rgb24PreviewSample::new(
                        (point.x_pixel_index + 0.5) as f32,
                        (point.y_pixel_index + 0.5) as f32,
                        point.opacity as f32,
                    );
                }
            }
        });
    }

    throw_if_cancellation_requested(cancellation_token)?;
    Ok(samples)
}
