use std::sync::Arc;

use super::*;
use crate::api::ViewerEye;
use crate::remap::tests::remap_test_support::{
    at, at_opacity, design_39mm, noise_frame, plan_from_function, sample_of,
};
use crate::remap::{remap_map_builder, FrameResampler, PlaneBlackLevels, RemapEyeRequest};
use crate::CancellationTokenSource;

fn rect(width: usize, height: usize) -> PixelRect {
    PixelRect {
        left: 0,
        top: 0,
        right: width as i64,
        bottom: height as i64,
    }
}

fn identity(width: usize, height: usize) -> SourceWindow {
    SourceWindow {
        ax: 1.0,
        bx: 0.0,
        ay: 1.0,
        by: 0.0,
        first_column: 0,
        last_column: width as i64 - 1,
        first_row: 0,
        last_row: height as i64 - 1,
    }
}

fn render(plan: &RemapPlan, image: &FloatRgbaImage<'_>, window: &SourceWindow) -> Vec<[f32; 4]> {
    let width = plan.output_eye_size_pixels() as usize;
    let height = plan.output_eye_height_pixels() as usize;
    let mut result = vec![[f32::NAN; 4]; width * height];
    let mut output = FloatRgbaImageMut::from_slice(result.as_flattened_mut(), width, height).unwrap();
    sample_eye(
        plan,
        image,
        window,
        &mut output,
        0,
        0,
        &rect(width, height),
        &CancellationToken::none(),
    )
    .unwrap();
    result
}

#[test]
fn identity_window_matches_both_eyes_of_the_planar_resampler_within_one_code() {
    let (width, height, size) = (256, 144, 96);
    let plans = [ViewerEye::Left, ViewerEye::Right].map(|eye| {
        let lens = design_39mm().scale_to(width as i32, height as i32).unwrap();
        let request = RemapEyeRequest::new(lens, eye, size as i32);
        Arc::new(remap_map_builder::build(&request, 0, &CancellationToken::none()).unwrap())
    });
    let reference = FrameResampler::new(&plans, PlaneBlackLevels::rgb(), 0, None).unwrap();
    let codes = noise_frame(width, height, 3, 10);
    let mut expected = vec![0; reference.output_frame_bytes()];
    reference.resample(&codes, &mut expected).unwrap();

    let mut pixels = vec![[1.0; 4]; width * height];
    for (i, pixel) in pixels.iter_mut().enumerate() {
        for (plane, value) in pixel[..3].iter_mut().enumerate() {
            *value = sample_of(&codes, width, height, plane, i % width, i / width) as f32 / 65535.0;
        }
    }
    let source = FloatRgbaImage::from_slice(pixels.as_flattened(), width, height).unwrap();
    let mut result = vec![[f32::NAN; 4]; 2 * size * size];
    let mut destination = FloatRgbaImageMut::from_slice(result.as_flattened_mut(), 2 * size, size).unwrap();
    for (i, plan) in plans.iter().enumerate() {
        sample_eye(
            plan,
            &source,
            &identity(width, height),
            &mut destination,
            (i * size) as i64,
            0,
            &rect(2 * size, size),
            &CancellationToken::none(),
        )
        .unwrap();
    }
    for (i, pixel) in result.iter().enumerate() {
        for (plane, value) in pixel[..3].iter().enumerate() {
            assert!(value.is_finite());
            let actual = (value * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let code = sample_of(&expected, 2 * size, size, plane, i % (2 * size), i / (2 * size));
            assert!(
                actual.abs_diff(code) <= 1,
                "pixel {i}, channel {plane}, {actual} vs {code}"
            );
        }
    }
}

#[test]
fn whole_pixel_crop_preserves_interior_bits_and_clears_undelivered_rows() {
    let plan = plan_from_function(24, 32, 24, |x, y| at(x as f64 + 0.8125, y as f64 + 0.125));
    let pixels: Vec<_> = (0..32 * 24 * 4).map(|i| (i * 331 % 547) as f32 / 509.0).collect();
    let whole = FloatRgbaImage::from_slice(&pixels, 32, 24).unwrap();
    let crop = FloatRgbaImage::from_slice(&pixels[32 * 4 * 4..32 * 4 * 20], 32, 16).unwrap();
    let reference = render(&plan, &whole, &identity(32, 24));
    let cropped = render(
        &plan,
        &crop,
        &SourceWindow {
            by: -4.0,
            ..identity(32, 16)
        },
    );
    for (i, pixel) in cropped.iter().enumerate() {
        match i / 24 {
            0..=3 | 20..=23 => assert_eq!(*pixel, [0.0; 4]),
            5..=17 => assert_eq!(pixel.map(f32::to_bits), reference[i].map(f32::to_bits)),
            _ => {}
        }
    }
}

#[test]
fn scaled_fitted_cropped_and_split_frames_give_the_same_camera_positions() {
    // The camera is 64 x 32. Each tuple gives the file-region offset, the
    // host dimensions, and the scaled picture in host pixels before clipping.
    for (offset, width, height, left, top, picture_width, picture_height) in [
        (0, 32, 24, 0, 4, 32, 16),   // Fit
        (0, 96, 36, 0, -6, 96, 48),  // Fill
        (0, 52, 28, -6, -2, 64, 32), // Crop
        (0, 128, 24, 0, 0, 128, 24), // Stretch
        (32, 28, 16, 6, 0, 16, 16),  // Fit, one eye
        (32, 48, 32, 0, -8, 48, 48), // Fill, one eye
        (32, 36, 26, 2, -3, 32, 32), // Crop, one eye
        (32, 56, 64, 0, 0, 56, 64),  // Stretch, one eye
    ] {
        let ax = picture_width as f64 / (64 - offset) as f64;
        let ay = picture_height as f64 / 32.0;
        let window = SourceWindow {
            ax,
            bx: left as f64 + (0.5 - offset as f64) * ax - 0.5,
            ay,
            by: top as f64 + 0.5 * ay - 0.5,
            first_column: left.max(0),
            last_column: (left + picture_width).min(width) - 1,
            first_row: top.max(0),
            last_row: (top + picture_height).min(height) - 1,
        };
        let mut pixels = vec![[-7.0; 4]; (width * height) as usize];
        for row in window.first_row..=window.last_row {
            for column in window.first_column..=window.last_column {
                let x = (column - left) as f64 / ax + 0.5 / ax + offset as f64 - 0.5;
                let y = (row - top) as f64 / ay + 0.5 / ay - 0.5;
                pixels[(row * width + column) as usize] = [x as f32 / 64.0, y as f32 / 32.0, 0.5, 1.0];
            }
        }
        let source = FloatRgbaImage::from_slice(pixels.as_flattened(), width as usize, height as usize).unwrap();
        let plan = plan_from_function(37, 64, 32, |x, y| at(x as f64 * 1.63 + 1.0, y as f64 * 0.75 + 2.0));
        let result = render(&plan, &source, &window);
        let mut checked = 0;
        for (i, pixel) in result.iter().enumerate() {
            let sample = plan.try_get_sample((i % 37) as i32, i / 37).unwrap();
            let x = sample.x_pixel_index();
            let y = sample.y_pixel_index();
            if ax * x + window.bx < window.first_column as f64 - 0.5
                || ax * x + window.bx > window.last_column as f64 + 0.5
                || ay * y + window.by < window.first_row as f64 - 0.5
                || ay * y + window.by > window.last_row as f64 + 0.5
            {
                assert_eq!(*pixel, [0.0; 4]);
                continue;
            }
            assert!(
                (pixel[0] as f64 * 64.0 - x).abs() <= 0.3 / ax.min(1.0),
                "{window:?}, {x}, {pixel:?}"
            );
            assert!(
                (pixel[1] as f64 * 32.0 - y).abs() <= 0.3 / ay.min(1.0),
                "{window:?}, {y}, {pixel:?}"
            );
            assert!((pixel[2] - 0.5).abs() <= 1e-5 && (pixel[3] - 1.0).abs() <= 1e-5);
            checked += 1;
        }
        assert!(checked > 200);
    }
}

#[test]
fn nearest_picture_taps_never_sample_letterbox_bars_even_at_half_pixel_edges() {
    let plan = plan_from_function(16, 16, 16, |x, y| {
        at_opacity(x as f64 - 0.5, y as f64 - 0.5, (x + 2 * y) as f64 / 45.0)
    });
    let window = SourceWindow {
        first_column: 3,
        last_column: 11,
        first_row: 4,
        last_row: 12,
        ..identity(16, 16)
    };
    let mut pixels = vec![[-7.0; 4]; 16 * 16];
    for y in 4..=12 {
        pixels[16 * y + 3..16 * y + 12].fill([1.0; 4]);
    }
    let source = FloatRgbaImage::from_slice(pixels.as_flattened(), 16, 16).unwrap();
    for (i, pixel) in render(&plan, &source, &window).into_iter().enumerate() {
        let (x, y) = (i % 16, i / 16);
        if (3..=12).contains(&x) && (4..=13).contains(&y) {
            let opacity = plan.try_get_sample(x as i32, y).unwrap().opacity() as f32;
            assert!(pixel.into_iter().all(|value| (value - opacity).abs() < 1e-5));
        } else {
            assert_eq!(pixel, [0.0; 4]);
        }
    }
}

#[test]
fn hdr_and_negative_values_survive_bicubic_sampling_and_alpha_fades_with_colour() {
    let plan = plan_from_function(16, 16, 16, |x, y| {
        let opacity = match x {
            0 | 7 | 15 => 0.0,
            1..=4 => x as f64 * 0.2,
            _ => 1.0,
        };
        at_opacity(x as f64 + 0.37, y as f64 + 0.23, opacity)
    });
    let pixel = [-0.5, 4.0, 1.25, 0.75];
    let pixels = vec![pixel; 16 * 16];
    let source = FloatRgbaImage::from_slice(pixels.as_flattened(), 16, 16).unwrap();
    for (i, actual) in render(&plan, &source, &identity(16, 16)).into_iter().enumerate() {
        let opacity = plan
            .try_get_sample((i % 16) as i32, i / 16)
            .map_or(0.0, |s| s.opacity() as f32);
        for channel in 0..4 {
            assert!((actual[channel] - pixel[channel] * opacity).abs() < 1e-5);
        }
    }
}

#[test]
fn alpha_uses_the_colour_kernel_even_where_the_lens_fades() {
    let plan = plan_from_function(8, 8, 8, |x, y| at_opacity(x as f64 + 0.25, y as f64 + 0.375, 0.5));
    let pixels: Vec<_> = (0..64)
        .map(|index| {
            let alpha = if index % 8 >= 4 { 1.0 } else { 0.0 };
            [alpha, 0.5 * alpha, 0.25 * alpha, alpha]
        })
        .collect();
    let source = FloatRgbaImage::from_slice(pixels.as_flattened(), 8, 8).unwrap();
    let result = render(&plan, &source, &identity(8, 8));
    for &[red, green, blue, alpha] in &result {
        assert_eq!([red, green, blue], [alpha, alpha * 0.5, alpha * 0.25]);
    }
    // A subpixel sample of the step includes both lit taps, with a negative
    // lobe just before the transition which must survive in alpha too.
    let weights = BicubicKernel::default_kernel().weights_for_phase(64);
    let opacity = 32768.0 / 65535.0;
    assert!((result[2][3] - weights[3] * opacity).abs() < 1e-6);
    assert!((result[3][3] - (weights[2] + weights[3]) * opacity).abs() < 1e-6);
}

#[test]
fn bottom_up_padded_rows_match_packed_top_first_rows_and_padding_is_untouched() {
    let plan = plan_from_function(9, 9, 9, |x, y| at(x as f64 + 0.5, y as f64 - 0.25));
    let input: Vec<f32> = (0..9 * 9 * 4).map(|i| i as f32).collect();
    let normal = FloatRgbaImage::from_slice(&input, 9, 9).unwrap();
    let expected = render(&plan, &normal, &identity(9, 9));
    let mut buffer = vec![-7.0; 40 * 9];
    let mut out = buffer.clone();
    for (y, row) in buffer.chunks_exact_mut(40).rev().enumerate() {
        row[..36].copy_from_slice(normal.row(y));
    }
    // SAFETY: Each initialized array has nine disjoint rows of 40 floats.
    // Start at the highest row and step back 160 bytes per scanline.
    let (source, mut destination) = unsafe {
        (
            FloatRgbaImage::from_raw(buffer.as_ptr().add(40 * 8), 9, 9, -160),
            FloatRgbaImageMut::from_raw(out.as_mut_ptr().add(40 * 8), 9, 9, -160),
        )
    };
    sample_eye(
        &plan,
        &source,
        &identity(9, 9),
        &mut destination,
        0,
        0,
        &rect(9, 9),
        &CancellationToken::none(),
    )
    .unwrap();
    for (y, row) in out.chunks_exact(40).rev().enumerate() {
        assert_eq!(&row[..36], expected[y * 9..(y + 1) * 9].as_flattened());
        assert_eq!(&row[36..], &[-7.0; 4]);
    }
}

#[test]
fn disjoint_render_windows_write_only_their_intersection_with_the_eye() {
    let plan = plan_from_function(12, 12, 12, |x, y| at(x as f64, y as f64));
    let input: Vec<_> = (0..12 * 12 * 4).map(|i| i as f32).collect();
    let source = FloatRgbaImage::from_slice(&input, 12, 12).unwrap();
    let mut whole = vec![-9.0; 16 * 16 * 4];
    let mut halves = whole.clone();
    let draw = |pixels: &mut [f32], clip| {
        let mut out = FloatRgbaImageMut::from_slice(pixels, 16, 16).unwrap();
        sample_eye(
            &plan,
            &source,
            &identity(12, 12),
            &mut out,
            -2,
            3,
            &clip,
            &CancellationToken::none(),
        )
        .unwrap();
    };
    draw(&mut whole, rect(16, 16));
    draw(
        &mut halves,
        PixelRect {
            right: 7,
            ..rect(16, 16)
        },
    );
    for (index, pixel) in halves.chunks_exact(4).enumerate() {
        let (x, y) = (index % 16, index / 16);
        if x < 7 && (3..15).contains(&y) {
            assert_eq!(pixel, &source.row(y - 3)[4 * (x + 2)..4 * (x + 3)]);
        } else {
            assert_eq!(pixel, &[-9.0; 4]);
        }
    }
    draw(
        &mut halves,
        PixelRect {
            left: 7,
            ..rect(16, 16)
        },
    );
    assert_eq!(halves, whole);
}

#[test]
fn inconsistent_dimensions_and_cancelled_work_are_rejected() {
    assert!(FloatRgbaImage::from_slice(&[], 0, 3).is_err());
    assert!(FloatRgbaImage::from_slice(&[0.0; 3], 1, 1).is_err());
    assert!(FloatRgbaImageMut::from_slice(&mut [], usize::MAX, 1).is_err());
    let source = FloatRgbaImage::from_slice(&[1.0; 4], 1, 1).unwrap();
    let mut pixels = [-7.0; 4];
    let mut output = FloatRgbaImageMut::from_slice(&mut pixels, 1, 1).unwrap();
    let plan = plan_from_function(1, 1, 1, |_, _| at(0.0, 0.0));
    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();
    assert!(matches!(
        sample_eye(
            &plan,
            &source,
            &identity(1, 1),
            &mut output,
            0,
            0,
            &rect(1, 1),
            &cancellation.token()
        ),
        Err(Error::OperationCanceled)
    ));
    assert_eq!(pixels, [-7.0; 4]);
}
