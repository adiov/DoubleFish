use super::*;
use crate::CancellationTokenSource;

const SIZE: usize = TRACK_SIZE;

fn image(horizontal: isize, vertical: isize, turn: f32, roll: f32) -> Vec<u8> {
    let mut image = Vec::with_capacity(SIZE * SIZE * 6);
    let (a, b) = turn.to_radians().sin_cos();
    let (s, c) = roll.to_radians().sin_cos();
    for row in 0..SIZE {
        for i in 0..2 * SIZE {
            let x = (i % SIZE) as isize + if i >= SIZE { horizontal } else { 0 };
            let y = row as isize + if i >= SIZE { vertical } else { 0 };
            let d = ray(x as f64, y as f64, SIZE);
            let (u, v) = (d.x * c - d.y * s, d.y * c + d.x * s);
            let (x, y, z) = (u * b + d.z * a, v, d.z * b - u * a);
            // Textured sphere looked at from different orientations, with a colour
            // and exposure difference between eyes.
            let value = 124.0
                + 46.0 * (x * 74.0 + z * 35.0).sin() * (y * 51.0).cos()
                + 37.0 * (z * 60.0 + y * 24.0 - x * 53.0).cos()
                + 31.0 * (x * 37.0 - y * 56.0 + z * 12.0).sin();
            image.extend(if i >= SIZE {
                [(value * 0.8) as u8, (value * 0.95) as u8, value as u8]
            } else {
                [value as u8; 3]
            });
        }
    }
    image
}

fn push(scan: &mut ComfortAnalyzer, seconds: f64, rgb: &[u8]) {
    scan.push(seconds, SIZE * 2, SIZE, rgb).unwrap();
}

#[test]
fn stable_stereo_is_clear_despite_different_exposures() {
    let mut scan = ComfortAnalyzer::default();
    let frame = image(1, 0, 0.0, 0.0);
    push(&mut scan, 0.0, &frame);
    push(&mut scan, 0.5, &frame);
    assert_eq!(scan.finish(), ComfortReport { samples: 2, ..Default::default() });
}

#[test]
fn sensor_noise_in_a_dim_room_does_not_hide_a_vertical_offset() {
    let mut scan = ComfortAnalyzer::default();
    let mut frame = image(0, 3, 0.0, 0.0);
    let mut seed = 193_u32;
    for pixel in frame.chunks_exact_mut(3) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = (seed >> 28) as u8;
        for value in pixel {
            *value = 12 + *value / 5 + noise;
        }
    }
    push(&mut scan, 0.0, &frame);
    let report = scan.finish();
    assert_eq!(report.inconclusive, 0);
    assert!(report.moments.iter().any(|m| m.issue == ComfortIssue::VerticalOffset));
}

#[test]
fn low_detail_is_inconclusive_and_does_not_invent_depth_changes() {
    let mut scan = ComfortAnalyzer::default();
    push(&mut scan, 2.0, &image(0, 0, 0.0, 0.0));
    push(&mut scan, 2.5, &vec![103; SIZE * SIZE * 6]);
    push(&mut scan, 3.0, &image(7, 0, 0.0, 0.0));
    let report = scan.finish();
    assert_eq!(report.inconclusive, 2);
    assert!(!report.moments.iter().any(|m| m.issue == ComfortIssue::DepthChange));
}

#[test]
fn reports_source_times_and_merges_only_consecutive_flags() {
    let mut scan = ComfortAnalyzer::default();
    let offset = image(0, 3, 0.0, 0.0);
    push(&mut scan, 12.5, &offset);
    push(&mut scan, 13.0, &offset);
    push(&mut scan, 13.5, &image(0, 0, 0.0, 0.0));
    push(&mut scan, 14.0, &offset);
    assert_eq!(scan.finish().moments, [
        ComfortMoment { seconds: 12.5, end_seconds: 13.0, issue: ComfortIssue::VerticalOffset },
        ComfortMoment { seconds: 14.0, end_seconds: 14.0, issue: ComfortIssue::VerticalOffset },
    ]);
}

#[test]
fn horizontal_jump_marks_both_size_and_change_but_a_steady_scene_does_not_repeat_the_change() {
    let mut scan = ComfortAnalyzer::default();
    let near = image(7, 0, 0.0, 0.0);
    push(&mut scan, 0.0, &image(0, 0, 0.0, 0.0));
    push(&mut scan, 1.0, &near);
    push(&mut scan, 2.0, &near);
    let report = scan.finish();
    assert!(report.moments.contains(&ComfortMoment { seconds: 1.0, end_seconds: 2.0, issue: ComfortIssue::LargeDisparity }));
    assert!(report.moments.contains(&ComfortMoment { seconds: 1.0, end_seconds: 1.0, issue: ComfortIssue::DepthChange }));
}

#[test]
fn a_close_subject_off_axis_can_change_image_rows_without_vertical_misalignment() {
    // Both rays differ only along the baseline before normalization.
    let d = ray(55.0, 50.0, SIZE);
    let right = Vector3::normalize(d - Vector3::UNIT_X * 0.16);
    let pixel = |angle: f32| (0.5 + f64::from(angle) / std::f64::consts::PI) * SIZE as f64 - 0.5;
    let pair = StereoMatch {
        left_x: 55,
        left_y: 50,
        right_x: pixel(right.x.atan2(right.z)),
        right_y: pixel(-right.y.asin()),
        quality: 1.0,
    };
    assert!((pair.right_y - 50.0).abs() > 1.0);
    let (depth, vertical) = separation(&pair, SIZE);
    assert!(depth > 4.0 && vertical < 0.001);
}

#[test]
fn coherent_view_rotation_detects_camera_movement() {
    for (yaw, roll, issue) in [(12.0, 0.0, ComfortIssue::RapidMotion), (0.0, 6.0, ComfortIssue::CameraRoll)] {
        let mut scan = ComfortAnalyzer::default();
        push(&mut scan, 0.0, &image(0, 0, 0.0, 0.0));
        push(&mut scan, 0.5, &image(0, 0, yaw, roll));
        let report = scan.finish();
        assert!(report.moments.iter().any(|m| m.issue == issue), "{issue:?}: {report:?}");
    }
}

#[test]
fn cancelled_invalid_or_out_of_order_samples_do_not_modify_the_report() {
    let mut scan = ComfortAnalyzer::default();
    let frame = image(0, 0, 0.0, 0.0);
    push(&mut scan, 2.0, &frame);
    let cancel = CancellationTokenSource::new();
    cancel.cancel();
    assert!(scan.push_with_token(2.5, SIZE * 2, SIZE, &frame, &cancel.token()).unwrap_err().is_cancelled());
    for seconds in [2.0, 1.0, f64::NAN, f64::INFINITY] {
        assert!(scan.push(seconds, SIZE * 2, SIZE, &frame).is_err());
    }
    assert!(scan.push(3.0, SIZE * 2, SIZE, &frame[1..]).is_err());
    assert!(scan.push(3.0, usize::MAX, usize::MAX, &[]).is_err());
    assert_eq!(scan.finish(), ComfortReport { samples: 1, ..Default::default() });
}
