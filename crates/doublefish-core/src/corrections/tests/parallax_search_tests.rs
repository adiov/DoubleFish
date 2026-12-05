//! Port of tests/DoubleFish.Core.Tests/Calibration/ParallaxSearchTests.cs.

use sha2::{Digest, Sha256};

use super::parallax_test_support::{design_52mm, next_single, sample};
use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel, SourcePixel, ViewerEye};
use crate::calibration::{factory_eye_rotation, factory_lens_defaults};
use crate::corrections::parallax_detector::{self, Grid, Keypoint, POINTS_PER_CELL};
use crate::corrections::parallax_reprojection::{EyeAdjustment, ParallaxPair, ParallaxReprojection};
use crate::corrections::parallax_search::{self, ParallaxCandidate};
use crate::corrections::{automatic_parallax, parallax_descriptor, parallax_feature_grid};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::cmath;
use crate::support::test_support::assert_equal_precision;
use crate::CancellationToken;

fn factory() -> FactoryLensModel {
    design_52mm()
}

fn original_adjustment() -> EyeAdjustment {
    EyeAdjustment::new(0.0, 0.0, RotationMatrix::IDENTITY, RotationMatrix::IDENTITY)
}

/// `Assert.Single(reprojection.Prepare([pair]))`.
fn single<T: Copy>(items: Vec<T>) -> T {
    assert_eq!(1, items.len());
    items[0]
}

#[test]
fn triangulation_explains_horizontal_disparity_at_different_depths() {
    for depth in [0.4, 2.0, 15.0] {
        let factory = factory();
        let reprojection = ParallaxReprojection::new(&factory);
        let pair = sample(&factory, ViewDirection::new(0.1 * depth, -0.18 * depth, depth), 0);
        let prepared = single(reprojection.prepare(&[pair]));
        let original = original_adjustment();

        assert!(
            (pair.left.x_pixels - pair.right.x_pixels - (factory.left_eye.center_x_pixels - factory.right_eye.center_x_pixels))
                .abs()
                > 0.1
        );
        let error = reprojection.error_squared(&prepared, &original, false);
        assert!((0.0..=1e-6).contains(&error), "{error}");
        let error = reprojection.error_squared(&prepared, &original, true);
        assert!((0.0..=1e-6).contains(&error), "{error}");
        assert!(reprojection.error_squared(&prepared, &EyeAdjustment { shift_y: 8.0, ..original }, false) > 15.0);
    }
}

#[test]
fn parallel_optical_axes_provide_no_usable_depth() {
    let factory = factory();
    let reprojection = ParallaxReprojection::new(&factory);
    let left_centre = SourcePixel::new(factory.left_eye.center_x_pixels, factory.left_eye.center_y_pixels, 0.0);
    let right_centre = SourcePixel::new(factory.right_eye.center_x_pixels, factory.right_eye.center_y_pixels, 0.0);
    let pair = single(reprojection.prepare(&[ParallaxPair::new(left_centre, right_centre, 0)]));
    let original = original_adjustment();

    assert_eq!(f64::INFINITY, reprojection.error_squared(&pair, &original, false));
}

#[test]
fn cached_right_eye_rays_preserve_scores_and_reject_invalid_features_at_each_centre() {
    let factory = factory();
    let reprojection = ParallaxReprojection::new(&factory);
    let sample = sample(&factory, ViewDirection::new(0.1, -0.18, 2.0), 0);
    let edge = factory.right_eye.center_x_pixels
        + factory.image_radius_pixels(ViewerEye::Right, factory.fov_degrees / 2.0) * factory.right_eye.magnify_horizontal;
    let at_edge = ParallaxPair { right: SourcePixel::new(edge, factory.right_eye.center_y_pixels, 0.0), ..sample };
    let pairs = reprojection.prepare(&[at_edge, sample]);
    for (shift_x, expected) in [(2.0, 2), (-2.0, 1)] {
        let centre = EyeAdjustment { shift_x, ..original_adjustment() };
        let rays = reprojection.prepare_right_rays(&pairs, &centre);
        assert_eq!(rays.len(), expected);
        for pan in [-0.1, 0.2] {
            let rotation = factory_eye_rotation::from_camera_angles(pan, -0.07, 0.02);
            let adjustment = EyeAdjustment { right_rotation: rotation, right_inverse: rotation.inverse(), ..centre };
            for &(pair, ray) in &rays {
                let direct = reprojection.error_squared(pair, &adjustment, false);
                assert_eq!(direct.to_bits(), reprojection.error_squared_from_lens_ray(pair, ray, &adjustment, false).to_bits());
            }
        }
    }
}

#[test]
fn lens_direction_shear_is_undone_during_calibration_reprojection() {
    let factory = factory();
    let sheared = FactoryLensModel {
        left_calibration_shift_nanometres: (800_000, -900_000),
        right_calibration_shift_nanometres: (-500_000, 1_300_000),
        ..factory.clone()
    };
    let project = |eye: ViewerEye, right: f64, shift: (i32, i32)| {
        factory.project_lens_direction_to_source(eye, right - f64::from(shift.0) * 4e-9, 0.45 - f64::from(shift.1) * 4e-9, 2.0)
    };
    let half_baseline = sheared.baseline_millimetres / 2000.0;
    let pair = ParallaxPair::new(
        project(ViewerEye::Left, 0.3 + half_baseline, sheared.left_calibration_shift_nanometres),
        project(ViewerEye::Right, 0.3 - half_baseline, sheared.right_calibration_shift_nanometres),
        0,
    );
    let original = original_adjustment();
    let calibrated = ParallaxReprojection::new(&sheared);
    let unsheared = ParallaxReprojection::new(&factory);

    let error = calibrated.error_squared(&single(calibrated.prepare(&[pair])), &original, false);
    assert!((0.0..=1e-6).contains(&error), "{error}");
    assert!(unsheared.error_squared(&single(unsheared.prepare(&[pair])), &original, false) > 1.0);
}

#[test]
fn ranked_features_retain_known_disparity_in_native_pixel_units() {
    const WIDTH: usize = 1024;
    const HEIGHT: usize = 540;
    const HALF: usize = WIDTH / 2;
    const DX: usize = 11;
    const DY: usize = 2;
    let mut image = vec![0_f32; WIDTH * HEIGHT];
    let mut random = DotNetRandom::new(287);
    for y in 0..HEIGHT - DY {
        for x in DX..HALF {
            let value = next_single(&mut random);
            image[y * WIDTH + HALF + x] = value;
            image[(y + DY) * WIDTH + x - DX] = value;
        }
    }

    let factory = factory();
    let pairs =
        parallax_feature_grid::r#match(&image, WIDTH as i32, HEIGHT as i32, &factory, &CancellationToken::none(), 0).unwrap().pairs;

    assert!(pairs.len() > 40);
    let native_scale = f64::from(factory.frame_width_pixels) / WIDTH as f64;
    let agreeing: Vec<&ParallaxPair> = pairs
        .iter()
        .filter(|pair| {
            (pair.left.x_pixels - pair.right.x_pixels - (HALF + DX) as f64 * native_scale).abs() < 0.5
                && (pair.right.y_pixels - pair.left.y_pixels - DY as f64 * native_scale).abs() < 0.5
        })
        .collect();
    assert!(agreeing.len() as f64 > pairs.len() as f64 * 0.80);
    assert!(agreeing.iter().any(|pair| pair.rank == 0));
    assert!(agreeing.iter().any(|pair| pair.rank == 1));
}

#[test]
fn native_feature_grid_uses_single_eye_margins_and_counts_only_complete_cells() {
    let grid = parallax_feature_grid::feature_grid(4096, 4320, 1.0, 1.0);

    assert_eq!(Grid { margin_x: 40, margin_y: 864, cell_width: 200, cell_height: 400, across: 20, down: 6 }, grid);
}

#[test]
fn native_matching_accepts_the_luma_band_in_source_coordinates() {
    const WIDTH: usize = 1024;
    const HEIGHT: usize = 832;
    const HALF: usize = WIDTH / 2;
    let mut random = DotNetRandom::new(534);
    let mut image = vec![0_f32; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..HALF {
            let luma = next_single(&mut random);
            image[y * WIDTH + x] = luma;
            image[y * WIDTH + HALF + x] = luma;
        }
    }

    let lens = FactoryLensModel { frame_width_pixels: WIDTH as i32, frame_height_pixels: HEIGHT as i32, ..factory() };
    let (first, end) = parallax_feature_grid::native_analysis_rows(WIDTH as i32, HEIGHT as i32);
    let band = image[first as usize * WIDTH..end as usize * WIDTH].to_vec();
    let token = CancellationToken::none();
    let full = parallax_feature_grid::r#match(&image, WIDTH as i32, HEIGHT as i32, &lens, &token, 0).unwrap();
    let compact = parallax_feature_grid::r#match(&band, WIDTH as i32, HEIGHT as i32, &lens, &token, first).unwrap();

    assert!(first > 0);
    assert!(!full.pairs.is_empty());
    assert_eq!(full.cell_count, compact.cell_count);
    assert_eq!(full.pairs, compact.pairs);
}

#[test]
fn seeded_descriptor_coordinates_match_the_reference_pattern() {
    let offsets = parallax_descriptor::pattern();
    let mut signed_bytes = vec![0_u8; 2 * offsets.len()];
    assert_eq!(65, offsets.len());
    for (i, offset) in offsets.iter().enumerate() {
        signed_bytes[2 * i] = offset.0 as u8;
        signed_bytes[2 * i + 1] = offset.1 as u8;
    }

    let hash: String = Sha256::digest(&signed_bytes).iter().map(|byte| format!("{byte:02X}")).collect();
    assert_eq!("67BAAB2A304E69EB452FE9A43F8E19E40E30390649F34C91A8B5F98BF3BF4F23", hash);
}

#[test]
fn prepared_luma_produces_the_expected_descriptor_and_ranked_cell_responses() {
    const DIMENSION: i32 = 64;
    let mut luma = vec![0_f32; (DIMENSION * DIMENSION) as usize];
    for y in 0..DIMENSION {
        for x in 0..DIMENSION {
            let red = (3 * x + 7 * y + 2 * x * y) % 256;
            let green = (11 * x + 3 * y + x * y) % 256;
            let blue = (2 * x + 13 * y + 3 * x * y) % 256;
            luma[(y * DIMENSION + x) as usize] = parallax_descriptor::linear_luma(red, green, blue);
        }
    }

    let token = CancellationToken::none();
    let (detection, comparison) = parallax_descriptor::prepare_images(&luma, DIMENSION, DIMENSION, &token).unwrap();
    assert_eq!(0x5a9c73aa12dadca9_u64, parallax_descriptor::describe(&comparison, DIMENSION, 32, 32));
    let keypoints = parallax_detector::find(
        &detection,
        DIMENSION,
        0,
        Grid { margin_x: 20, margin_y: 20, cell_width: 24, cell_height: 24, across: 1, down: 1 },
        &token,
        POINTS_PER_CELL,
        0.0,
        false,
    )
    .unwrap();
    assert_eq!(13, keypoints.len());
    assert_eq!(Keypoint { x: 28, y: 31, response: 6814, cell: 0 }, keypoints[0]);
    assert_eq!(Keypoint { x: 28, y: 30, response: 5517, cell: 0 }, keypoints[2]);
    assert_eq!(Keypoint { x: 28, y: 23, response: 4498, cell: 0 }, keypoints[keypoints.len() - 1]);
}

#[test]
fn image_row_band_keeps_both_filter_halos_at_the_first_and_last_feature_rows() {
    const WIDTH: i32 = 64;
    const HEIGHT: i32 = 96;
    const FIRST_FEATURE_ROW: i32 = 29;
    const END_FEATURE_ROW: i32 = 67;
    const DESCRIPTOR_RADIUS: i32 = 12;
    let mut random = DotNetRandom::new(572);
    let mut luma = vec![0_f32; (WIDTH * HEIGHT) as usize];
    for value in &mut luma {
        *value = next_single(&mut random);
    }

    let token = CancellationToken::none();
    let full = parallax_descriptor::prepare_images(&luma, WIDTH, HEIGHT, &token).unwrap();
    let halo = parallax_descriptor::image_preparation_halo();
    let first_row = FIRST_FEATURE_ROW - halo;
    let row_count = END_FEATURE_ROW - FIRST_FEATURE_ROW + 2 * halo;
    let band = parallax_descriptor::prepare_image_rows(&luma, WIDTH, first_row, row_count, &token).unwrap();

    let origin = FIRST_FEATURE_ROW - DESCRIPTOR_RADIUS;
    let count = (WIDTH * (END_FEATURE_ROW - FIRST_FEATURE_ROW + 2 * DESCRIPTOR_RADIUS)) as usize;
    let full_start = (origin * WIDTH) as usize;
    let band_start = ((origin - first_row) * WIDTH) as usize;
    assert_eq!(full.0[full_start..full_start + count], band.0[band_start..band_start + count]);
    assert_eq!(full.1[full_start..full_start + count], band.1[band_start..band_start + count]);
}

#[test]
fn stabilization_luma_uses_the_low_byte_for_out_of_range_detector_values() {
    for (level, stabilization_code, parallax_code) in [(2_f32, 90_u8, 255_u8), (-0.05_f32, 91, 0)] {
        const DIMENSION: i32 = 128;
        let luma = vec![level; (DIMENSION * DIMENSION) as usize];
        let token = CancellationToken::none();
        let stabilization =
            parallax_descriptor::prepare_stabilization_images(&luma, DIMENSION, DIMENSION, 32, 32, 64, 64, &token).unwrap();
        let parallax = parallax_descriptor::prepare_images(&luma, DIMENSION, DIMENSION, &token).unwrap();

        const CENTER: usize = (DIMENSION * 64 + 64) as usize;
        assert_eq!(stabilization_code, stabilization.0[CENTER]);
        assert_eq!(parallax_code, parallax.0[CENTER]);
    }
}

#[test]
fn reference_grid_reduces_misalignment_even_when_the_low_coverage_attempt_is_forced() {
    const ADDED_PAN: f64 = 1.10;
    const ADDED_TILT: f64 = -0.25;
    let factory = factory();
    let expected =
        factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(ADDED_PAN, ADDED_TILT, 0.0));
    let changed = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + 16.0,
            center_y_pixels: factory.right_eye.center_y_pixels - 38.0,
            yaw_degrees: expected.yaw_degrees,
            pitch_degrees: expected.pitch_degrees,
            roll_degrees: expected.roll_degrees,
            ..factory.right_eye
        },
        ..factory.clone()
    };
    let mut pairs: Vec<ParallaxPair> = Vec::new();
    for y in -4..=4_i32 {
        for x in -4..=4_i32 {
            let depth = 0.5 + f64::from(x + 4 + (y + 4) % 3) * 0.4;
            pairs.push(sample(
                &changed,
                ViewDirection::new(f64::from(x) * depth / 7.0, f64::from(y) * depth / 8.0, depth),
                (x + y) & 1,
            ));
        }
    }

    let token = CancellationToken::none();
    assert!(parallax_search::estimate(&factory, &pairs, 190, false, &token).unwrap().is_none());
    let fitted = parallax_search::estimate(&factory, &pairs, 190, true, &token).unwrap();

    let fitted = fitted.expect("a forced estimate");
    // `Assert.Same`: the left eye is the factory's own.
    assert_eq!(factory.left_eye, fitted.lens_model.left_eye);
    assert!((0.0..=0.10).contains(&fitted.after_degrees), "{}", fitted.after_degrees);
    assert!(fitted.after_degrees < 0.15 * fitted.before_degrees);
    assert!(fitted.error16 < 3.0);
    assert_equal_precision(
        f64::from(fitted.candidate.x),
        fitted.lens_model.right_eye.center_x_pixels - factory.right_eye.center_x_pixels,
        9,
    );
    assert_equal_precision(
        -f64::from(fitted.candidate.y),
        fitted.lens_model.right_eye.center_y_pixels - factory.right_eye.center_y_pixels,
        9,
    );
    let matrix = factory_eye_rotation::to_matrix(&fitted.lens_model.right_eye);
    assert_equal_precision(
        f64::from(fitted.candidate.pan) * 0.05,
        angles::to_degrees(cmath::atan2(matrix.get(2, 0), matrix.get(2, 2))),
        9,
    );
    assert_equal_precision(f64::from(fitted.candidate.tilt) * 0.05, angles::to_degrees(cmath::asin(-matrix.get(2, 1))), 9);
}

#[test]
fn chooses_the_three_reference_analysis_frames() {
    for (attempt, source_frame) in [(0, 525_i64), (1, 350), (2, 262)] {
        assert_eq!(source_frame, automatic_parallax::reference_frame(1050, attempt));
    }
}

#[test]
fn joint_refinement_prunes_candidates_beyond_the_configured_accumulated_limits() {
    let candidates = parallax_search::generate_candidates(ParallaxCandidate::new(140, -140, 80, -80), 4, 1, 4, 1);

    assert_eq!(6 * 6 * 5 * 5, candidates.len());
    assert!(candidates.contains(&ParallaxCandidate::new(141, -141, 80, -80)));
    for candidate in &candidates {
        assert!((136..=141).contains(&candidate.x));
        assert!((-141..=-136).contains(&candidate.y));
        assert!((76..=80).contains(&candidate.pan));
        assert!((-80..=-76).contains(&candidate.tilt));
    }
}

#[test]
fn native_serial_tie_comparison_examines_pan_tilt_y_and_x_in_order() {
    let earlier = ParallaxCandidate::new(0, 0, 0, 0);
    assert!(ParallaxCandidate::new(-11, -11, 1, -11).is_later_in_native_serial_order(&earlier));
    assert!(ParallaxCandidate::new(-11, -11, 0, 1).is_later_in_native_serial_order(&earlier));
    assert!(ParallaxCandidate::new(-11, 1, 0, 0).is_later_in_native_serial_order(&earlier));
    assert!(ParallaxCandidate::new(1, 0, 0, 0).is_later_in_native_serial_order(&earlier));
    assert!(!ParallaxCandidate::new(11, 11, 11, -1).is_later_in_native_serial_order(&ParallaxCandidate::new(0, 0, 11, 0)));
    assert!(!earlier.is_later_in_native_serial_order(&earlier));
}

#[test]
fn only_recorded_r5c_52mm_calibration_selects_native_serial_ties() {
    let recorded = FactoryLensModel { is_eos_r5c: true, source: CalibrationSource::ClipMetadata, ..factory() };
    let rf39 = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), 3840, 2160, None, None).unwrap()
    };

    assert!(parallax_search::uses_native_serial_tie_order(&recorded));
    assert!(!parallax_search::uses_native_serial_tie_order(&FactoryLensModel { is_eos_r5c: false, ..recorded.clone() }));
    assert!(!parallax_search::uses_native_serial_tie_order(&FactoryLensModel {
        source: CalibrationSource::LensDefault,
        ..recorded.clone()
    }));
    assert!(!parallax_search::uses_native_serial_tie_order(&rf39));
}

#[test]
fn coverage_is_measured_before_discarding_rays_with_invalid_projection() {
    let factory = factory();
    let valid = sample(&factory, ViewDirection::new(0.2, 0.4, 2.0), 0);
    let invalid_ray = ParallaxPair { left: SourcePixel::new(-10000.0, -10000.0, 0.0), rank: 1, ..valid };

    let fitted = parallax_search::estimate(&factory, &[valid, invalid_ray], 2, false, &CancellationToken::none()).unwrap();

    let fitted = fitted.expect("an estimate");
    assert_eq!(2, fitted.feature_count);
    assert_eq!(0.5, fitted.detection_ratio);
}
