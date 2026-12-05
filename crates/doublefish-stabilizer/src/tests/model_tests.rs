//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/ModelTests.cs.

use std::f64::consts::PI;

use super::support::assert_equal_precision;
use crate::dotnet::cmath;
use crate::synthetic::SyntheticClip;
use crate::{
    eligibility, luma_frames, motion_model, AdaptedParameters, AnalysisOptions, EyeProjection,
    FisheyeEyeLens, Mat3,
};

const DEG: f64 = PI / 180.0;

#[test]
fn elementary_matrices_follow_note03() {
    // Rx(a) = [[1,0,0],[0,c,-s],[0,s,c]], Ry(a) = [[c,0,s],[0,1,0],[-s,0,c]], Rz(a) = [[c,-s,0],[s,c,0],[0,0,1]]
    let a = 0.3;
    let (c, s) = (cmath::cos(a), cmath::sin(a));
    assert_eq!(Mat3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c), Mat3::rx(a));
    assert_eq!(Mat3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c), Mat3::ry(a));
    assert_eq!(Mat3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0), Mat3::rz(a));
}

#[test]
fn roll_psi_lambda_round_trips() {
    let m = Mat3::from_roll_psi_lambda(0.21, -0.13, 0.4);
    let (roll, psi, lambda) = m.to_roll_psi_lambda();
    assert_equal_precision(0.21, roll, 12);
    assert_equal_precision(-0.13, psi, 12);
    assert_equal_precision(0.4, lambda, 12);
}

#[test]
fn motion_model_round_trips_and_previous_to_current_is_the_transpose() {
    let increment = motion_model::camera_increment(1.2, -0.7, 0.9, None);
    let (p, t, r) = motion_model::from_camera_increment(&increment, None);
    assert_equal_precision(1.2, p, 10);
    assert_equal_precision(-0.7, t, 10);
    assert_equal_precision(0.9, r, 10);
    let product = motion_model::previous_to_current(1.2, -0.7, 0.9, None) * increment;
    assert!(product.angle() < 1e-7);
}

#[test]
fn default_path_axis_means_positive_pan_turns_the_camera_left() {
    // Camera increment = camera f -> camera f-1. Forward (-z) of the new camera, seen from the old one.
    let (x, y, z) = motion_model::camera_increment(10.0, 0.0, 0.0, None).apply(0.0, 0.0, -1.0);
    assert!(x < 0.0 && y.abs() < 1e-12 && z < 0.0); // turned towards -x = left
    let (x, y, _z) = motion_model::camera_increment(0.0, 10.0, 0.0, None).apply(0.0, 0.0, -1.0);
    assert!(y > 0.0 && x.abs() < 1e-12); // turned up
}

#[test]
fn lens_design_values_give_the_r90_of_the_notes() {
    // note 04: R90 = 17 060 578 x 90 / 190 / 4400 = 1836.67 px; pitch 4400 nm (note 08).
    let lens = SyntheticClip::default_lens(8192, 4320);
    assert_equal_precision(1836.67, lens.left.r90, 2);
    assert_equal_precision(4096.0 + 9_250_000.0 / 4400.0, lens.left.center_x, 6); // left eye on the right half
    assert_equal_precision(4096.0 - 9_250_000.0 / 4400.0, lens.right.center_x, 6);
    assert_equal_precision(2160.0, lens.left.center_y, 6);
}

#[test]
fn lens_forward_follows_the_polynomial_of_note03() {
    // r(theta) = R90 * t * (1 + (k1 t + ... + k6 t^6) / 100), t = theta / 90 deg.
    let k = vec![0.002968, -6.548597, 0.381183, 2.281880, 1.585225, -0.586418];
    let projection = EyeProjection::new(&FisheyeEyeLens {
        distortion_percent: Some(k),
        field_of_view_degrees: 140.0,
        ..FisheyeEyeLens::new(0.0, 0.0, 1043.069)
    })
    .unwrap();
    // note 03 2.1 table, "full model (poly only)": 345.33 px at 30 deg, 680.17 at 60, 789.99 at 70.
    assert_equal_precision(345.33, projection.radius_of_theta(30.0 * DEG), 1);
    assert_equal_precision(680.17, projection.radius_of_theta(60.0 * DEG), 1);
    assert_equal_precision(789.99, projection.radius_of_theta(70.0 * DEG), 1);
}

#[test]
fn pixel_to_ray_inverts_ray_to_pixel() {
    let lens = SyntheticClip::default_lens(8192, 4320);
    let eye = FisheyeEyeLens {
        magnify_x: 1.0257,
        magnify_y: 1.0262,
        lens_to_rig: Mat3::from_roll_psi_lambda(0.002, 0.005, -0.004),
        ..lens.left.clone()
    };
    let projection = EyeProjection::new(&eye).unwrap();
    let mut worst = 0.0f64;
    for i in 0..2000i32 {
        let theta = (0.05 + 94.0 * ((i * 37) % 2000) as f64 / 2000.0) * DEG;
        let phi = i as f64 * 0.7;
        let (dx, dy, dz) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let (rx, ry, rz) = eye.lens_to_rig.apply(dx, dy, dz);
        let (x, y) = projection
            .try_ray_to_pixel(rx, ry, rz)
            .expect("ray to pixel");
        let (bx, by, bz, theta_back) = projection.try_pixel_to_ray(x, y).expect("pixel to ray");
        assert_equal_precision(theta, theta_back, 5);
        let error = cmath::acos((rx * bx + ry * by + rz * bz).clamp(-1.0, 1.0)) / DEG;
        worst = worst.max(error);
    }

    assert!(worst < 2e-4, "round trip error {worst} deg"); // 2e-4 deg = 0.004 px at full resolution
}

#[test]
fn forward_ray_on_the_axis_hits_the_centre_and_positive_y_is_up() {
    let projection = EyeProjection::new(&FisheyeEyeLens::new(100.0, 80.0, 90.0)).unwrap();
    let (x, y) = projection
        .try_ray_to_pixel(0.0, 0.0, -1.0)
        .expect("on the axis");
    assert_equal_precision(100.0, x, 9);
    assert_equal_precision(80.0, y, 9);
    // 45 degrees up: equidistant radius R90 / 2, towards smaller y (image y grows downwards).
    let (x, y) = projection
        .try_ray_to_pixel(0.0, cmath::sin(45.0 * DEG), -cmath::cos(45.0 * DEG))
        .expect("45 degrees up");
    assert_equal_precision(100.0, x, 6);
    assert_equal_precision(80.0 - 45.0, y, 6);
}

#[test]
fn frame_rate_adaptation_matches_the_note_table() {
    // note 05 4.4a table: fps, period, drift span, max_det tilt/pan, roll
    let rows: [(i32, i32, i32, i32, f64, f64); 3] = [
        (30000, 1001, 301, 5, 3.996, 2.997),
        (60000, 1001, 602, 10, 1.998, 1.4985),
        (24000, 1001, 241, 4, 4.0, 3.0),
    ];
    for (num, den, period, span, max_pan_tilt, max_roll) in rows {
        let a = AdaptedParameters::compute(&AnalysisOptions::default(), num as f64 / den as f64)
            .unwrap();
        assert_eq!(period, a.period);
        assert_eq!(span, a.drift_span);
        assert_equal_precision(max_pan_tilt, a.max_det_pan, 3);
        assert_equal_precision(max_pan_tilt, a.max_det_tilt, 3);
        assert_equal_precision(max_roll, a.max_det_roll, 3);
        // stage ranges are clamped to the scaled limits; the refinement stage (1.0 / 1.0 / 0.7) stays.
        assert_equal_precision(4.0f64.min(max_pan_tilt), a.stages[0].tilt_range, 3);
        assert_equal_precision(4.0f64.min(max_pan_tilt), a.stages[1].pan_range, 3);
        assert_equal_precision(3.0f64.min(max_roll), a.stages[2].roll_range, 3);
        assert_eq!(1.0, a.stages[3].pan_range);
        assert_eq!(0.7, a.stages[3].roll_range);
        assert_eq!(1.0, a.long_stages[0].roll_range);
    }
}

#[test]
fn long_limits_are_scaled_too() {
    let a = AdaptedParameters::compute(&AnalysisOptions::default(), 60000.0 / 1001.0).unwrap();
    assert_equal_precision(5.0 * 29.97 / 60.0, a.max_det_pan_long, 9);
    assert_equal_precision(1.5 * 29.97 / 60.0, a.warning_degrees, 9);
}

#[test]
fn minimum_clip_length_rule() {
    // note 05 section 3: 10 * ceil(fps) < frameCount, 1001 treated as 1000.
    let rows: [(i64, i32, i32, bool); 8] = [
        (1050, 60000, 1001, true),
        (601, 60000, 1001, true),
        (600, 60000, 1001, false),
        (301, 30000, 1001, true),
        (300, 30000, 1001, false),
        (241, 24000, 1001, true),
        (251, 25, 1, true),
        (250, 25, 1, false),
    ];
    for (frames, num, den, expected) in rows {
        assert_eq!(
            expected,
            eligibility::is_long_enough(frames, num, den).unwrap(),
            "{frames} frames at {num}/{den}"
        );
    }
}

#[test]
fn box_shrink_splits_eyes_and_keeps_geometry() {
    // 8 x 4 frame, shrink 2 -> two 2 x 2 eye images.
    let pixels: Vec<u16> = (0..32).map(|i| i * 10).collect();

    let frame = luma_frames::from_full_frame_u16(&pixels, 8, 4, 2, true).unwrap();
    assert_eq!(2, frame.left.width);
    assert_eq!(2, frame.left.height);
    assert_eq!(4.0, frame.left.origin_x); // left eye = right half
    assert_eq!(0.0, frame.right.origin_x);
    assert_eq!(2.0, frame.left.scale);
    // right eye (left half), first block: pixels 0, 1, 8, 9 -> mean 45
    assert_eq!(45f32, frame.right.pixels[0]);
    // left eye (right half), first block: pixels 4, 5, 12, 13 -> mean 85
    assert_eq!(85f32, frame.left.pixels[0]);
    // working pixel 0 covers source pixels 4 and 5: centre 4.5
    assert_equal_precision(4.5, frame.left.to_source_x(0.0), 12);
    assert_equal_precision(0.0, frame.left.from_source_x(4.5), 12);

    let floats: Vec<f32> = pixels.iter().map(|p| *p as f32).collect();
    let from_float = luma_frames::from_full_frame(&floats, 8, 4, 2, true).unwrap();
    assert_eq!(frame.left.pixels, from_float.left.pixels);
    assert_eq!(frame.right.pixels, from_float.right.pixels);
    assert_eq!(2160, luma_frames::working_height(4320, 2160));
    assert_eq!(2160, luma_frames::working_height(2160, 2160));
    assert_eq!(1080, luma_frames::working_height(1080, 2160));
    assert_eq!(2, luma_frames::shrink_factor(4320, 2160));
}
