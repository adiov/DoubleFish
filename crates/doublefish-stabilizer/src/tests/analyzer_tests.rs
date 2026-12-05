//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/AnalyzerTests.cs.

use std::f64::consts::PI;

use super::dotnet_random::DotNetRandom;
use super::support::{assert_equal_precision, long_tests_enabled};
use crate::dotnet::{cmath, max_f64, sort_f32};
use crate::keypoints::EyeKeypoints;
use crate::matching::RayPairs;
use crate::rotation_solver::RotationSolver;
use crate::stabilization_analyzer::analyze;
use crate::synthetic::{synthetic_benchmark, SyntheticClip, SyntheticOptions};
use crate::{
    luma_frames, motion_model, path_smoother, stabilization_application, AdaptedParameters,
    AnalysisOptions, AnalysisProgress, AnalysisRequest, CancellationToken, CorrectionStrength,
    FrameStatus, SmoothingOptions, StabilizerError,
};

const DEG: f64 = PI / 180.0;

/// Quarter-size clip (eye image 1024 x 1080) so that the default test run stays short.
fn small_clip(frames: i32, num: i32, den: i32, jitter: f64) -> SyntheticClip {
    SyntheticClip::new(Some(SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: frames,
        fps_numerator: num,
        fps_denominator: den,
        jitter_scale: jitter,
        seed: 1,
        ..SyntheticOptions::default()
    }))
}

/// `SmallClip(frames)` with the C# defaults (59.94 fps, jitter 1).
fn small(frames: i32) -> SyntheticClip {
    small_clip(frames, 60000, 1001, 1.0)
}

fn options(threads: i32) -> AnalysisOptions {
    AnalysisOptions {
        max_threads: threads,
        enforce_minimum_length: false,
        ..AnalysisOptions::default()
    }
}

// ------------------------------------------------------------ solver alone

#[test]
fn solver_recovers_a_rotation_from_rays_with_outliers() {
    let mut random = DotNetRandom::new(4);
    let mut pairs = RayPairs::new();
    let mut a = EyeKeypoints::new(2000);
    let mut b = EyeKeypoints::new(2000);
    let rotation = motion_model::previous_to_current(1.3, -0.8, 0.9, None);
    for i in 0..2000 {
        let theta = cmath::acos(1.0 - random.next_double());
        let phi = random.next_double() * 2.0 * PI; // uniform on the front hemisphere
        let (x, y, z) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let (mut bx, mut by, mut bz) = rotation.apply(x, y, z);
        if i % 4 == 0 {
            // 25 % outliers: a different, consistent motion (a moving object) plus scatter
            (bx, by, bz) = motion_model::previous_to_current(-0.5, 0.9, 0.0, None).apply(x, y, z);
            bx += (random.next_double() - 0.5) * 0.02;
        }

        bx += (random.next_double() - 0.5) * 2e-4; // about 0.003 deg of measurement noise
        by += (random.next_double() - 0.5) * 2e-4;
        a.rx[i] = x as f32;
        a.ry[i] = y as f32;
        a.rz[i] = z as f32;
        b.rx[i] = bx as f32;
        b.ry[i] = by as f32;
        b.rz[i] = bz as f32;
        pairs.add(&a, i, &b, i);
    }

    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let result =
        RotationSolver::new(&options).solve_default(&pairs, &adapted.stages, 0.0, 0.0, 0.0);
    assert!(result.ok);
    assert_equal_precision(1.3, result.pan, 2);
    assert_equal_precision(-0.8, result.tilt, 2);
    assert_equal_precision(0.9, result.roll, 2);
    println!(
        "solver: {:.5} {:.5} {:.5}, inliers {}/{}",
        result.pan, result.tilt, result.roll, result.inliers, result.matches
    );

    // too few matches: failure, zero motion
    let mut few = RayPairs::new();
    for i in 0..5 {
        few.add(&a, i, &b, i);
    }

    let failed = RotationSolver::new(&options).solve_default(&few, &adapted.stages, 0.0, 0.0, 0.0);
    assert!(!failed.ok);
    assert_eq!(0.0, failed.pan);
}

#[test]
fn select_kth_is_the_order_statistic() {
    let mut random = DotNetRandom::new(1);
    for _trial in 0..50 {
        let count = 1 + random.next_below(300);
        let mut values: Vec<f32> = (0..count).map(|_| random.next_below(40) as f32).collect();
        let mut sorted = values.clone();
        sort_f32(&mut sorted);
        let k = random.next_below(values.len() as i32) as usize;
        assert_eq!(sorted[k], RotationSolver::select_kth(&mut values, k));
    }
}

// ------------------------------------------------------------ whole analysis on the synthetic clip

#[test]
fn analyser_recovers_the_path_of_the_synthetic_clip() {
    for (num, den, expected_span) in [(60000, 1001, 10usize), (30000, 1001, 5)] {
        let clip = small_clip(150, num, den, if num > 40000 { 1.0 } else { 0.6 });
        let (report, result) =
            synthetic_benchmark::run(&clip, Some(options(8)), None, None).unwrap();
        println!("{report}");
        assert_eq!(expected_span as i32, result.adapted.drift_span);
        assert_eq!(1080, result.working_height);
        assert_eq!(0, report.failed_frames);
        assert_eq!(0, report.failed_anchors);
        assert_eq!(0.0, result.path.path_pan()[0]);
        assert_eq!(0.0, result.path.path_tilt()[0]);
        assert_eq!(0.0, result.path.path_roll()[0]);
        // per-frame motion, at a QUARTER of the working size of the real clip
        assert!(
            report.chained_pan.max < 0.01
                && report.chained_tilt.max < 0.01
                && report.chained_roll.max < 0.01,
            "raw frame-to-frame error"
        );
        assert!(
            report.motion_pan.max < 0.01
                && report.motion_tilt.max < 0.01
                && report.motion_roll.max < 0.01,
            "motion error after drift correction"
        );
        // accumulated error against the method's ideal path
        assert!(
            report.drift_max_pan < 0.02
                && report.drift_max_tilt < 0.02
                && report.drift_max_roll < 0.02,
            "accumulated drift"
        );
        // drift anchors are flagged every span frames
        let status = result.path.status().unwrap();
        assert!(status[expected_span].has(FrameStatus::DRIFT_ANCHOR));
        assert!(!status[expected_span + 1].has(FrameStatus::DRIFT_ANCHOR));
        assert!(!status[0].has(FrameStatus::DRIFT_ANCHOR));
    }
}

#[test]
fn result_does_not_depend_on_the_thread_count() {
    let clip = small(45);
    let run = |threads: i32| {
        analyze(
            &clip.create_request(Some(options(threads))),
            &|f, h| clip.provide(f, h),
            None,
            None,
        )
        .unwrap()
    };
    let one = run(1);
    let many = run(8);
    let three = run(3);
    for other in [&many, &three] {
        // bit-exact
        assert!(one
            .path
            .path_pan()
            .iter()
            .zip(other.path.path_pan())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(one
            .path
            .path_tilt()
            .iter()
            .zip(other.path.path_tilt())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(one
            .path
            .path_roll()
            .iter()
            .zip(other.path.path_roll())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(one.path.path_pan(), other.path.path_pan());
        assert_eq!(one.path.path_tilt(), other.path.path_tilt());
        assert_eq!(one.path.path_roll(), other.path.path_roll());
        assert_eq!(one.match_counts, other.match_counts);
        assert_eq!(one.path.status(), other.path.status());
    }
}

#[test]
fn drift_correction_replaces_the_chained_sum_by_the_direct_measurement() {
    // With the drift correction off the path is the plain running sum of the frame-to-frame results.
    let clip = small(45);
    let plain = analyze(
        &clip.create_request(Some(AnalysisOptions {
            drift_offset_span: 0,
            ..options(8)
        })),
        &|f, h| clip.provide(f, h),
        None,
        None,
    )
    .unwrap();
    let mut sum = 0.0;
    for f in 1..45 {
        sum += plain.chained_motion_pan[f];
        assert_equal_precision(sum, plain.path.path_pan()[f], 12);
    }

    assert_eq!(0, plain.adapted.drift_span);
    assert!(!plain
        .path
        .status()
        .unwrap()
        .iter()
        .any(|s| s.has(FrameStatus::DRIFT_ANCHOR)));

    // With it on, the path over each span equals the true rotation over that span (as one triple),
    // closer than the chained sum is.
    let anchored = analyze(
        &clip.create_request(Some(options(8))),
        &|f, h| clip.provide(f, h),
        None,
        None,
    )
    .unwrap();
    let (mut worst_anchored, mut worst_plain) = (0.0f64, 0.0f64);
    for f in (10..45).step_by(10) {
        let (p, t, r) = motion_model::from_camera_increment(
            &(clip.camera_to_world[f - 10].transpose() * clip.camera_to_world[f]),
            None,
        );
        let a = &anchored.path;
        worst_anchored = max_f64(
            worst_anchored,
            (a.path_tilt()[f] - a.path_tilt()[f - 10] - t).abs(),
        );
        worst_anchored = max_f64(
            worst_anchored,
            (a.path_pan()[f] - a.path_pan()[f - 10] - p).abs(),
        );
        worst_anchored = max_f64(
            worst_anchored,
            (a.path_roll()[f] - a.path_roll()[f - 10] - r).abs(),
        );
        worst_plain = max_f64(
            worst_plain,
            (plain.path.path_tilt()[f] - plain.path.path_tilt()[f - 10] - t).abs(),
        );
    }

    println!("span rotation error: anchored {worst_anchored:.5} deg, plain sum (tilt) {worst_plain:.5} deg");
    assert!(worst_anchored < 0.005, "anchored {worst_anchored}");
}

#[test]
fn a_missing_frame_gets_zero_motion_and_the_drift_step_repairs_the_path() {
    let clip = small(45);
    let result = analyze(
        &clip.create_request(Some(options(8))),
        &|f, h| {
            if f == 17 {
                Ok(None)
            } else {
                clip.provide(f, h)
            }
        },
        None,
        None,
    )
    .unwrap();
    let status = result.path.status().unwrap();
    assert!(status[17].has(FrameStatus::FAILED));
    assert!(status[18].has(FrameStatus::FAILED));
    assert_eq!(0.0, result.chained_motion_pan[17]);
    assert_eq!(0.0, result.chained_motion_tilt[18]);
    assert_eq!(
        0,
        status.iter().filter(|s| s.has(FrameStatus::FAILED)).count() as i32 - 2
    );
    // frames 10 and 20 are present: the long match re-anchors the span, so frame 20 onwards is right again
    let (ideal_pan, ideal_tilt, ideal_roll) = clip.ideal_path(10, true);
    for f in 20..45 {
        assert!(
            (result.path.path_pan()[f] - ideal_pan[f]).abs() < 0.02,
            "pan frame {f}"
        );
        assert!(
            (result.path.path_tilt()[f] - ideal_tilt[f]).abs() < 0.02,
            "tilt frame {f}"
        );
        assert!(
            (result.path.path_roll()[f] - ideal_roll[f]).abs() < 0.02,
            "roll frame {f}"
        );
    }
}

#[test]
fn blank_frames_fail_quietly_with_zero_motion() {
    let lens = SyntheticClip::default_lens(1024, 540);
    let request = AnalysisRequest {
        frame_count: 12,
        fps_numerator: 30000,
        fps_denominator: 1001,
        source_height: 540,
        lens,
        options: options(8),
    };
    let result = analyze(
        &request,
        &|_f, h| {
            Ok(Some(luma_frames::from_full_frame(
                &vec![0f32; 1024 * 540],
                1024,
                540,
                h,
                true,
            )?))
        },
        None,
        None,
    )
    .unwrap();
    for v in result.path.path_pan() {
        assert_eq!(0.0, *v);
    }

    for s in result.path.status().unwrap().iter().skip(1) {
        assert!(s.has(FrameStatus::FAILED));
    }
}

#[test]
fn short_clips_are_refused_unless_the_rule_is_switched_off() {
    let clip = small(30);
    let request = clip.create_request(Some(AnalysisOptions::default()));
    assert!(matches!(
        analyze(&request, &|f, h| clip.provide(f, h), None, None),
        Err(StabilizerError::ClipTooShort(_))
    ));
}

#[test]
fn progress_is_monotone_and_cancellation_stops_the_run() {
    let clip = small(40);
    let mut seen: Vec<AnalysisProgress> = Vec::new();
    analyze(
        &clip.create_request(Some(options(4))),
        &|f, h| clip.provide(f, h),
        Some(&mut |p| seen.push(p)),
        None,
    )
    .unwrap();
    assert!(!seen.is_empty());
    assert_eq!(100, seen[seen.len() - 1].percent());
    assert_eq!(40, seen[seen.len() - 1].frames_done);
    for i in 1..seen.len() {
        assert!(seen[i].frames_done > seen[i - 1].frames_done);
    }

    let source = CancellationToken::new();
    let mut calls = 0;
    let outcome = analyze(
        &clip.create_request(Some(options(4))),
        &|f, h| clip.provide(f, h),
        Some(&mut |_p| {
            calls += 1;
            if calls == 2 {
                source.cancel();
            }
        }),
        Some(&source),
    );
    assert!(matches!(outcome, Err(StabilizerError::Canceled)));
    assert!(calls <= 3);
}

#[test]
fn end_to_end_analysed_correction_steadies_the_synthetic_camera() {
    // Analysis -> smoothing -> note-06 matrices, applied to the true camera orientations.
    // Jitter only (no deliberate sweep), so that everything the camera does should be removed.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: 150,
        jitter_scale: 1.5,
        pan_sweep_degrees: 0.0,
        tilt_sweep_degrees: 0.0,
        roll_sweep_degrees: 0.0,
        ..SyntheticOptions::default()
    }));
    let result = analyze(
        &clip.create_request(Some(options(8))),
        &|f, h| clip.provide(f, h),
        None,
        None,
    )
    .unwrap();
    let smoothing = SmoothingOptions {
        stability_half_window: Some(20),
        ..SmoothingOptions::default()
    };
    let corrected = path_smoother::smooth(
        &result.path,
        CorrectionStrength::PrioritizeStability,
        Some(&smoothing),
    )
    .unwrap();
    let applied = stabilization_application::build(&corrected, None).unwrap();
    let (mut raw, mut stabilised) = (0.0, 0.0);
    let mut count = 0;
    for f in 22..128 {
        raw += (clip.camera_to_world[f - 1].transpose() * clip.camera_to_world[f]).angle() / DEG;
        let (a, b) = (
            clip.camera_to_world[f - 1] * applied.frames[f - 1].s,
            clip.camera_to_world[f] * applied.frames[f].s,
        );
        stabilised += (a.transpose() * b).angle() / DEG;
        count += 1;
    }

    raw /= count as f64;
    stabilised /= count as f64;
    println!(
        "mean frame-to-frame camera rotation: raw {raw:.4} deg, stabilised {stabilised:.4} deg"
    );
    assert!(
        stabilised < 0.25 * raw,
        "raw {raw}, stabilised {stabilised}"
    );
}

/// The long run of the task statement: 620 frames at the real working size (eye image 2048 x 2160).
/// Takes about half a minute on 8 threads; enabled with the environment variable STAB_LONG=1.
#[test]
fn long_run_at_full_working_size() {
    if !long_tests_enabled() {
        println!("skipped: set STAB_LONG=1 to run");
        return;
    }

    let clip = SyntheticClip::new(Some(SyntheticOptions {
        frame_count: 620,
        ..SyntheticOptions::default()
    }));
    let (report, result) = synthetic_benchmark::run(
        &clip,
        Some(AnalysisOptions {
            max_threads: 8,
            ..AnalysisOptions::default()
        }),
        None,
        None,
    )
    .unwrap();
    println!("{report}");
    assert_eq!(2160, result.working_height);
    assert_eq!(0, report.failed_frames);
    assert!(
        report.motion_pan.max < 0.005
            && report.motion_tilt.max < 0.005
            && report.motion_roll.max < 0.005
    );
    assert!(
        report.drift_max_pan < 0.02 && report.drift_max_tilt < 0.02 && report.drift_max_roll < 0.02
    );
}
