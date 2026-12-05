//! Port of tests/DoubleFish.Core.Tests/Remap/FrameResamplerTests.cs.

use std::sync::Arc;

use super::dotnet_random::DotNetRandom;
use super::remap_test_support::{
    self as support, assert_in_range, at, at_opacity, design_39mm, frame, noise_frame, per_unit_39mm, plan_from_function,
    sample_of,
};
use crate::api::ViewerEye;
use crate::remap::bicubic_kernel::BicubicKernel;
use crate::remap::frame_resampler::FrameResampler;
use crate::remap::plane_black_levels::PlaneBlackLevels;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_map_builder;
use crate::remap::remap_plan::RemapPlan;
use crate::remap::remap_sample::RemapSourcePosition;
use crate::CancellationToken;

const SIZE: i32 = 48;
const SIZE_U: usize = SIZE as usize;
const PLANES: usize = 3;

fn resample_filled(resampler: &FrameResampler, source: &[u8], fill_before: u8) -> Vec<u8> {
    // Pre-filled with rubbish: the resampler must overwrite every sample.
    let mut output = vec![fill_before; resampler.output_frame_bytes()];
    resampler.resample(source, &mut output).unwrap();
    output
}

fn resample(resampler: &FrameResampler, source: &[u8]) -> Vec<u8> {
    resample_filled(resampler, source, 0xAB)
}

fn resampler(plans: &[Arc<RemapPlan>], black_levels: PlaneBlackLevels) -> FrameResampler {
    FrameResampler::new(plans, black_levels, 0, None).unwrap()
}

fn build(request: &RemapEyeRequest) -> Arc<RemapPlan> {
    Arc::new(remap_map_builder::build(request, 0, &CancellationToken::none()).unwrap())
}

#[test]
fn identity_map_returns_the_source_unchanged() {
    let source = noise_frame(SIZE_U, SIZE_U, PLANES, 1);
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| at(f64::from(column), f64::from(row)));
    let resampler = resampler(&[plan], PlaneBlackLevels::rgb());

    let output = resample(&resampler, &source);

    assert_eq!(source, output);
}

#[test]
fn whole_pixel_shift_moves_the_picture_and_repeats_the_border_pixel() {
    const SHIFT_X: i32 = 3;
    const SHIFT_Y: i32 = -2;
    let source = noise_frame(SIZE_U, SIZE_U, PLANES, 2);

    // Positions up to half a pixel beyond the outermost pixel centres are
    // on the frame; here whole-pixel positions are kept on it by clamping.
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| {
        at(f64::from((column + SHIFT_X).clamp(0, SIZE - 1)), f64::from((row + SHIFT_Y).clamp(0, SIZE - 1)))
    });
    let resampler = resampler(&[plan], PlaneBlackLevels::rgb());

    let output = resample(&resampler, &source);

    for plane in 0..PLANES {
        for row in 0..SIZE {
            for column in 0..SIZE {
                let expected = sample_of(
                    &source,
                    SIZE_U,
                    SIZE_U,
                    plane,
                    (column + SHIFT_X).clamp(0, SIZE - 1) as usize,
                    (row + SHIFT_Y).clamp(0, SIZE - 1) as usize,
                );
                assert_eq!(expected, sample_of(&output, SIZE_U, SIZE_U, plane, column as usize, row as usize));
            }
        }
    }
}

#[test]
fn sub_pixel_shift_of_a_smooth_picture_is_exact() {
    // A tilted plane plus a gentle parabola: the kernel with a = -0.5 reproduces both exactly.
    fn surface(x: f64, y: f64) -> f64 {
        2000.0 + (300.0 * x) + (170.0 * y) + (4.0 * x * x) + (2.0 * y * y)
    }
    let source = frame(SIZE_U, SIZE_U, 1, |_, column, row| surface(column as f64, row as f64) as u16);
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| at(f64::from(column) + 0.25, f64::from(row) + 0.625));
    let resampler =
        FrameResampler::new(&[plan], PlaneBlackLevels::single_plane(), 0, Some(BicubicKernel::catmull_rom())).unwrap();

    let output = resample(&resampler, &source);

    // Away from the border (where neighbours are repeated instead of following the surface).
    for row in 2..SIZE_U - 3 {
        for column in 2..SIZE_U - 3 {
            let expected = surface(column as f64 + 0.25, row as f64 + 0.625);
            assert_in_range(f64::from(sample_of(&output, SIZE_U, SIZE_U, 0, column, row)), expected - 0.51, expected + 0.51);
        }
    }
}

#[test]
fn arbitrary_positions_match_a_plain_double_precision_bicubic_inside_and_at_the_border() {
    for sharpness in [-0.5, -0.75] {
        const WIDTH: i32 = 40;
        const HEIGHT: i32 = 24;
        let (width, height) = (f64::from(WIDTH), f64::from(HEIGHT));
        let source = noise_frame(WIDTH as usize, HEIGHT as usize, PLANES, 3);
        let mut random = DotNetRandom::new(4);
        let mut positions = vec![vec![RemapSourcePosition::default(); SIZE_U]; SIZE_U];
        for row in positions.iter_mut() {
            for position in row.iter_mut() {
                // Whole frame, edges included: pixel indices from -0.5 to size - 0.5, on the 1/256 grid the map stores.
                let x = (((random.next_double() * width) - 0.5) * 256.0).round_ties_even() / 256.0;
                let y = (((random.next_double() * height) - 0.5) * 256.0).round_ties_even() / 256.0;
                *position = at(x, y);
            }
        }

        // The corners and edges explicitly.
        positions[0][0] = at(-0.5, -0.5);
        positions[0][1] = at(width - 0.5, height - 0.5);
        positions[0][2] = at(0.0, height - 1.0);
        positions[0][3] = at(width - 1.0, 0.0);
        positions[0][4] = at(width - 7.5, 3.25);
        positions[0][5] = at(width - 6.5, 3.25);

        let plan = plan_from_function(SIZE, WIDTH, HEIGHT, |column, row| positions[row as usize][column as usize]);
        let kernel = BicubicKernel::new(sharpness).unwrap();
        let resampler = FrameResampler::new(&[plan], PlaneBlackLevels::rgb(), 0, Some(&kernel)).unwrap();

        let output = resample(&resampler, &source);

        for plane in 0..PLANES {
            for row in 0..SIZE_U {
                for column in 0..SIZE_U {
                    let position = positions[row][column];
                    let exact = support::reference_bicubic(
                        &source,
                        WIDTH,
                        HEIGHT,
                        plane,
                        position.x_pixel_index,
                        position.y_pixel_index,
                        sharpness,
                    );
                    let expected = exact.clamp(0.0, 65535.0);

                    // Single precision arithmetic and rounding to a whole code: within one code of the exact value.
                    assert_in_range(
                        f64::from(sample_of(&output, SIZE_U, SIZE_U, plane, column, row)),
                        expected - 1.0,
                        expected + 1.0,
                    );
                }
            }
        }
    }
}

#[test]
fn overshoot_at_a_sharp_edge_is_limited_to_the_code_range() {
    // Black | white step: half way between the last black and first white
    // pixel the kernel stays in range, a quarter pixel into the white it overshoots.
    let source = frame(SIZE_U, SIZE_U, 1, |_, column, _| if column < SIZE_U / 2 { 0 } else { u16::MAX });
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| {
        at((f64::from(column) + 0.25).min(f64::from(SIZE - 1)), f64::from(row))
    });
    let resampler = resampler(&[plan], PlaneBlackLevels::single_plane());

    let output = resample(&resampler, &source);

    // Left of the edge the exact value is negative, right of it above 65535.
    assert_eq!(0, sample_of(&output, SIZE_U, SIZE_U, 0, (SIZE_U / 2) - 2, 10));
    assert_eq!(u16::MAX, sample_of(&output, SIZE_U, SIZE_U, 0, SIZE_U / 2, 10));
}

#[test]
fn opacity_fades_towards_each_planes_black() {
    // A flat picture: luma 40000, chroma 20000 and 50000. Opacity grows with the column.
    let flat: [u16; 3] = [40000, 20000, 50000];
    let source = frame(SIZE_U, SIZE_U, PLANES, |plane, _, _| flat[plane]);
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| {
        at_opacity(f64::from(column), f64::from(row), f64::from(column) / f64::from(SIZE - 1))
    });
    let resampler = resampler(&[plan], PlaneBlackLevels::yuv_limited_range());

    let output = resample(&resampler, &source);

    let black: [u16; 3] = [4096, 32768, 32768];
    for plane in 0..PLANES {
        for column in 0..SIZE_U {
            let opacity = column as f64 / f64::from(SIZE - 1);
            let expected = f64::from(black[plane]) + ((f64::from(flat[plane]) - f64::from(black[plane])) * opacity);
            assert_in_range(f64::from(sample_of(&output, SIZE_U, SIZE_U, plane, column, 7)), expected - 1.0, expected + 1.0);
        }

        // Column 0 has opacity 0: it is not even stored, and comes out exactly black.
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, 0, 7));
        assert_eq!(flat[plane], sample_of(&output, SIZE_U, SIZE_U, plane, SIZE_U - 1, 7));
    }
}

#[test]
fn pixels_without_picture_are_black_outside_the_lit_stretch_and_in_holes_within_it() {
    let source = frame(SIZE_U, SIZE_U, PLANES, |_, _, _| 60000);

    // Lit from column 10 to 39, with a hole at columns 20..24; rows 0..4 entirely dark.
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| {
        let lit = row >= 5 && (10..40).contains(&column) && !(20..=24).contains(&column);
        at_opacity(f64::from(column), f64::from(row), if lit { 1.0 } else { 0.0 })
    });
    let resampler = resampler(&[plan], PlaneBlackLevels::yuv_full_range());

    let output = resample(&resampler, &source);

    let black: [u16; 3] = [0, 32768, 32768];
    for plane in 0..PLANES {
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, 20, 2));
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, 9, 20));
        assert_eq!(60000, sample_of(&output, SIZE_U, SIZE_U, plane, 10, 20));
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, 22, 20));
        assert_eq!(60000, sample_of(&output, SIZE_U, SIZE_U, plane, 39, 20));
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, 40, 20));
        assert_eq!(black[plane], sample_of(&output, SIZE_U, SIZE_U, plane, SIZE_U - 1, SIZE_U - 1));
    }
}

#[test]
fn two_plans_are_placed_side_by_side_first_plan_on_the_left() {
    let source = noise_frame(SIZE_U, SIZE_U, PLANES, 5);
    let identity = plan_from_function(SIZE, SIZE, SIZE, |column, row| at(f64::from(column), f64::from(row)));
    let mirrored = plan_from_function(SIZE, SIZE, SIZE, |column, row| at(f64::from(SIZE - 1 - column), f64::from(row)));
    let resampler = resampler(&[identity, mirrored], PlaneBlackLevels::rgb());

    let output = resample(&resampler, &source);

    assert_eq!(2 * SIZE, resampler.output_width_pixels());
    assert_eq!(SIZE, resampler.output_height_pixels());
    assert_eq!(2 * SIZE_U * SIZE_U * PLANES * 2, resampler.output_frame_bytes());
    for plane in 0..PLANES {
        for row in (0..SIZE_U).step_by(5) {
            for column in 0..SIZE_U {
                let expected = sample_of(&source, SIZE_U, SIZE_U, plane, column, row);
                assert_eq!(expected, sample_of(&output, 2 * SIZE_U, SIZE_U, plane, column, row));
                assert_eq!(expected, sample_of(&output, 2 * SIZE_U, SIZE_U, plane, (2 * SIZE_U) - 1 - column, row));
            }
        }
    }
}

#[test]
fn real_lens_map_gives_bit_identical_frames_whatever_the_number_of_threads() {
    // A reduced copy of the 3840 x 2160 geometry keeps the test quick.
    let model = per_unit_39mm().scale_to(960, 540).unwrap();
    let plans = [
        build(&RemapEyeRequest::new(model.clone(), ViewerEye::Left, 256)),
        build(&RemapEyeRequest::new(model, ViewerEye::Right, 256)),
    ];
    let source = noise_frame(960, 540, PLANES, 6);
    let with_threads =
        |threads: i32| FrameResampler::new(&plans, PlaneBlackLevels::yuv_full_range(), threads, None).unwrap();

    let one_thread = resample(&with_threads(1), &source);
    let three_threads = resample_filled(&with_threads(3), &source, 0x11);
    let pool_default = resample_filled(&with_threads(0), &source, 0x77);

    assert!(one_thread == three_threads);
    assert!(one_thread == pool_default);

    // And the same instance gives the same frame again (no state carried between frames).
    let resampler = with_threads(0);
    assert!(resample(&resampler, &source) == resample_filled(&resampler, &source, 0x00));
}

#[test]
fn real_lens_map_shows_the_source_pixel_under_the_optical_centre_in_the_middle_of_the_eye() {
    // One bright dot on the left eye's optical centre; everything else dark.
    let model = design_39mm().scale_to(960, 540).unwrap();
    let dot_column = model.left_eye.center_x_pixels.floor() as i64;
    let dot_row = model.left_eye.center_y_pixels.floor() as i64;
    let source = frame(960, 540, 1, |_, column, row| {
        if (column as i64 - dot_column).abs() <= 2 && (row as i64 - dot_row).abs() <= 2 {
            50000
        } else {
            0
        }
    });
    let plans = [
        build(&RemapEyeRequest::new(model.clone(), ViewerEye::Left, 256)),
        build(&RemapEyeRequest::new(model, ViewerEye::Right, 256)),
    ];

    let output = resample(&resampler(&plans, PlaneBlackLevels::single_plane()), &source);

    // Left eye = left half of the output: its middle is lit, the right eye's middle is not.
    assert!(sample_of(&output, 512, 256, 0, 128, 128) > 30000);
    assert_eq!(0, sample_of(&output, 512, 256, 0, 256 + 128, 128));
}

#[test]
fn resampler_refuses_buffers_of_the_wrong_size_and_plans_that_do_not_fit_together() {
    let plan = plan_from_function(SIZE, SIZE, SIZE, |column, row| at(f64::from(column), f64::from(row)));
    let other_source = plan_from_function(SIZE, SIZE + 2, SIZE, |column, row| at(f64::from(column), f64::from(row)));
    let resampler = resampler(&[Arc::clone(&plan)], PlaneBlackLevels::rgb());

    assert_eq!(SIZE_U * SIZE_U * PLANES * 2, resampler.source_frame_bytes());
    let short_source = vec![0_u8; resampler.source_frame_bytes() - 2];
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    assert!(resampler.resample(&short_source, &mut output).unwrap_err().is_argument());
    let source = vec![0_u8; resampler.source_frame_bytes()];
    let mut long_output = vec![0_u8; resampler.output_frame_bytes() + 2];
    assert!(resampler.resample(&source, &mut long_output).unwrap_err().is_argument());
    assert!(FrameResampler::new(&[plan, other_source], PlaneBlackLevels::rgb(), 0, None).err().unwrap().is_argument());
    assert!(FrameResampler::new(&[], PlaneBlackLevels::rgb(), 0, None).err().unwrap().is_argument());
}

#[test]
fn tiny_source_frame_narrower_than_the_fast_path_needs_still_works() {
    const TINY: i32 = 5;
    let tiny = TINY as usize;
    let source = noise_frame(tiny, tiny, 1, 7);
    let plan = plan_from_function(SIZE, TINY, TINY, |column, row| {
        at(
            f64::from(column) * (f64::from(TINY) - 1.0) / f64::from(SIZE - 1),
            f64::from(row) * (f64::from(TINY) - 1.0) / f64::from(SIZE - 1),
        )
    });
    let resampler = resampler(&[plan], PlaneBlackLevels::single_plane());

    let output = resample(&resampler, &source);

    assert_eq!(sample_of(&source, tiny, tiny, 0, 0, 0), sample_of(&output, SIZE_U, SIZE_U, 0, 0, 0));
    assert_eq!(
        sample_of(&source, tiny, tiny, 0, tiny - 1, tiny - 1),
        sample_of(&output, SIZE_U, SIZE_U, 0, SIZE_U - 1, SIZE_U - 1)
    );
}
