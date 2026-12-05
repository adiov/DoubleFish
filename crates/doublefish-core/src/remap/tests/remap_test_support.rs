//! Port of tests/DoubleFish.Core.Tests/Remap/RemapTestSupport.cs: what the remap tests share.

#![allow(dead_code)]

use std::sync::Arc;

use super::dotnet_random::DotNetRandom;
use super::fixtures;
use crate::api::{ConversionSettings, FactoryEyeModel, FactoryLensModel, MediaInfo, ProjectionMode, ViewerEye};
// The lens models come from `fixtures.rs` (the C#'s own values) rather than from the Rust
// `FactoryLensDefaults.CreateModel`, so that a remap test fails only for a fault of remap; the
// test at the end of this file ties the two together.
use crate::remap::bicubic_kernel::BicubicKernel;
use crate::remap::remap_plan::{RemapPlan, RemapRow};
use crate::remap::remap_sample::{RemapSample, RemapSourcePosition};

/// Design values of the RF-S 3.9mm at 3840 x 2160: the factory optics without per-unit data.
pub(crate) fn design_39mm() -> FactoryLensModel {
    fixtures::design_39mm_3840x2160()
}

/// Design values of the RF 5.2mm (190 degrees) at 8192 x 4320.
pub(crate) fn design_52mm() -> FactoryLensModel {
    fixtures::design_52mm_8192x4320()
}

/// The RF-S 3.9mm with per-unit values of the size found in the sample clip (centre offsets,
/// magnification and rotation per eye), so that tests exercise every term of the model.
pub(crate) fn per_unit_39mm() -> FactoryLensModel {
    let design = design_39mm();
    FactoryLensModel {
        left_eye: FactoryEyeModel {
            center_x_pixels: design.left_eye.center_x_pixels - 47.4,
            center_y_pixels: design.left_eye.center_y_pixels - 24.0,
            magnify_horizontal: 1.0257,
            magnify_vertical: 1.0262,
            yaw_degrees: -0.003,
            pitch_degrees: 0.304,
            roll_degrees: -0.093,
            ..design.left_eye
        },
        right_eye: FactoryEyeModel {
            center_x_pixels: design.right_eye.center_x_pixels - 2.3,
            center_y_pixels: design.right_eye.center_y_pixels + 10.2,
            magnify_horizontal: 1.0234,
            magnify_vertical: 1.0234,
            yaw_degrees: 0.079,
            pitch_degrees: 0.502,
            roll_degrees: -0.082,
            ..design.right_eye
        },
        ..design
    }
}

/// `CalibratedSettings.Create(info, model, projection)`.
pub(crate) fn calibrated_settings(info: &MediaInfo, model: &FactoryLensModel, projection: ProjectionMode) -> ConversionSettings {
    crate::calibration::calibrated_settings::create(info, model, projection).expect("the model fits the clip")
}

/// The lens models of `fixtures.rs` (printed by the C#) are what the Rust
/// `FactoryLensDefaults.CreateModel` gives, bit for bit.
#[test]
fn fixtures_are_what_create_model_gives() {
    use crate::calibration::factory_lens_defaults::{create_model, rf_52mm_dual_fisheye, rf_s_39mm_dual_fisheye};

    assert_eq!(fixtures::design_39mm_3840x2160(), create_model(rf_s_39mm_dual_fisheye(), 3840, 2160, None, None).unwrap());
    assert_eq!(fixtures::design_52mm_8192x4320(), create_model(rf_52mm_dual_fisheye(), 8192, 4320, None, None).unwrap());
    assert_eq!(fixtures::design_52mm_256x135(), create_model(rf_52mm_dual_fisheye(), 256, 135, None, None).unwrap());
    assert_eq!(fixtures::design_52mm_1024x540(), create_model(rf_52mm_dual_fisheye(), 1024, 540, None, None).unwrap());
    assert_eq!(
        fixtures::design_52mm_3840x2160_sensor_33_792(),
        create_model(rf_52mm_dual_fisheye(), 3840, 2160, Some(33.792), None).unwrap()
    );
}

/// xUnit's `Assert.Equal(expected, actual, tolerance)` for doubles with a tolerance.
#[track_caller]
pub(crate) fn assert_equal_tolerance(expected: f64, actual: f64, tolerance: f64) {
    assert!((expected - actual).abs() <= tolerance, "expected {expected}, actual {actual}, tolerance {tolerance}");
}

/// xUnit's `Assert.InRange(actual, low, high)`.
#[track_caller]
pub(crate) fn assert_in_range(actual: f64, low: f64, high: f64) {
    assert!(actual >= low && actual <= high, "{actual} is not in the range {low} to {high}");
}

pub(crate) fn column_at_longitude(longitude_degrees: f64, eye_size_pixels: i32) -> f64 {
    (longitude_degrees * f64::from(eye_size_pixels) / 180.0) + (f64::from(eye_size_pixels) / 2.0) - 0.5
}

pub(crate) fn row_at_latitude(latitude_degrees: f64, eye_size_pixels: i32) -> f64 {
    (f64::from(eye_size_pixels) / 2.0) - 0.5 - (latitude_degrees * f64::from(eye_size_pixels) / 180.0)
}

/// A square map built from a function "output pixel -> source position".
pub(crate) fn plan_from_function(
    eye_size_pixels: i32,
    source_width_pixels: i32,
    source_height_pixels: i32,
    locate: impl Fn(i32, i32) -> RemapSourcePosition,
) -> Arc<RemapPlan> {
    let mut rows = Vec::with_capacity(eye_size_pixels as usize);
    for row in 0..eye_size_pixels {
        let mut samples = vec![RemapSample::default(); eye_size_pixels as usize];
        let mut first: Option<usize> = None;
        let mut last = 0;
        for column in 0..eye_size_pixels as usize {
            let position = locate(column as i32, row);
            samples[column] =
                if position.opacity > 0.0 { RemapSample::pack(&position).expect("a position on the frame") } else { RemapSample::default() };
            if samples[column].opacity_of_65535 != 0 {
                first = first.or(Some(column));
                last = column;
            }
        }

        rows.push(match first {
            None => RemapRow::empty(),
            Some(first) => RemapRow::new(first as i32, samples[first..=last].to_vec()),
        });
    }

    Arc::new(RemapPlan::new(ViewerEye::Left, eye_size_pixels, source_width_pixels, source_height_pixels, rows))
}

pub(crate) fn at(x_pixel_index: f64, y_pixel_index: f64) -> RemapSourcePosition {
    at_opacity(x_pixel_index, y_pixel_index, 1.0)
}

pub(crate) fn at_opacity(x_pixel_index: f64, y_pixel_index: f64, opacity: f64) -> RemapSourcePosition {
    RemapSourcePosition::new(x_pixel_index, y_pixel_index, opacity, 0.0)
}

/// A planar 16-bit frame filled from a function (plane, column, row) -> value.
pub(crate) fn frame(width_pixels: usize, height_pixels: usize, plane_count: usize, value: impl Fn(usize, usize, usize) -> u16) -> Vec<u8> {
    let mut frame = vec![0_u8; width_pixels * height_pixels * plane_count * 2];
    for plane in 0..plane_count {
        for row in 0..height_pixels {
            for column in 0..width_pixels {
                let index = (plane * width_pixels * height_pixels) + (row * width_pixels) + column;
                frame[2 * index..2 * index + 2].copy_from_slice(&value(plane, column, row).to_le_bytes());
            }
        }
    }

    frame
}

/// A frame of reproducible noise (`new Random(seed).NextBytes`).
pub(crate) fn noise_frame(width_pixels: usize, height_pixels: usize, plane_count: usize, seed: i32) -> Vec<u8> {
    let mut frame = vec![0_u8; width_pixels * height_pixels * plane_count * 2];
    DotNetRandom::new(seed).next_bytes(&mut frame);
    frame
}

pub(crate) fn sample_of(frame: &[u8], width_pixels: usize, height_pixels: usize, plane: usize, column: usize, row: usize) -> u16 {
    let index = (plane * width_pixels * height_pixels) + (row * width_pixels) + column;
    u16::from_le_bytes([frame[2 * index], frame[2 * index + 1]])
}

/// The 16-bit samples of a little-endian frame.
pub(crate) fn words_of(frame: &[u8]) -> Vec<u16> {
    frame.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

/// 16-bit samples as a little-endian frame.
pub(crate) fn bytes_of(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Straightforward bicubic interpolation in double precision with border replication: the
/// reference the resampler is compared with.
pub(crate) fn reference_bicubic(
    frame: &[u8],
    width_pixels: i32,
    height_pixels: i32,
    plane: usize,
    x_pixel_index: f64,
    y_pixel_index: f64,
    sharpness: f64,
) -> f64 {
    let column = x_pixel_index.floor() as i32;
    let row = y_pixel_index.floor() as i32;
    let mut sum = 0.0;
    for tap_y in -1..=2 {
        for tap_x in -1..=2 {
            let source_column = (column + tap_x).clamp(0, width_pixels - 1);
            let source_row = (row + tap_y).clamp(0, height_pixels - 1);
            let weight = BicubicKernel::weight(x_pixel_index - f64::from(column + tap_x), sharpness)
                * BicubicKernel::weight(y_pixel_index - f64::from(row + tap_y), sharpness);
            sum += weight
                * f64::from(sample_of(
                    frame,
                    width_pixels as usize,
                    height_pixels as usize,
                    plane,
                    source_column as usize,
                    source_row as usize,
                ));
        }
    }

    sum
}
