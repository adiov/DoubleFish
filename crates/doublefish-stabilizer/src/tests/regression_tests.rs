//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/RegressionTests.cs.
//!
//! One group of tests per defect of the independent conformance / correctness review
//! (numbering = order of the review's defect list).

use std::f64::consts::PI;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use super::dotnet_random::DotNetRandom;
use super::support::assert_equal_precision;
use crate::dotnet::cmath;
use crate::keypoints::{EyeKeypoints, KeypointDetector};
use crate::matching::RayPairs;
use crate::rotation_solver::{RotationSolver, SolveLimits, SolveResult};
use crate::synthetic::{synthetic_benchmark, SyntheticClip, SyntheticOptions, SyntheticTexture};
use crate::{
    motion_model, path_smoother, reference_cache_reader, stabilization_analyzer,
    stabilization_application, trajectory_file, AdaptedParameters, AnalysisOptions,
    AnalysisProgress, AnalysisRequest, AnalysisResult, CancellationToken, CorrectionStrength,
    DriftReferenceRule, EyeProjection, FrameProvider, FrameStatus, LumaImage, Mat3, ProviderError,
    SearchStage, SmoothingOptions, StabilizerError, StereoLumaFrame, Trajectory,
    ZeroWeightBehaviour,
};

const DEG: f64 = PI / 180.0;

fn options(threads: i32) -> AnalysisOptions {
    AnalysisOptions {
        max_threads: threads,
        enforce_minimum_length: false,
        ..AnalysisOptions::default()
    }
}

/// Quarter-size clip: eye image 1024 x 1080.
fn small(frames: i32) -> SyntheticOptions {
    SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: frames,
        ..SyntheticOptions::default()
    }
}

fn still(frames: i32) -> SyntheticOptions {
    SyntheticOptions {
        pan_sweep_degrees: 0.0,
        tilt_sweep_degrees: 0.0,
        roll_sweep_degrees: 0.0,
        jitter_scale: 0.0,
        ..small(frames)
    }
}

fn try_analyze(
    clip: &SyntheticClip,
    options: AnalysisOptions,
    provider: Option<&FrameProvider<'_>>,
) -> Result<AnalysisResult, StabilizerError> {
    let request = clip.create_request(Some(options));
    match provider {
        Some(provider) => stabilization_analyzer::analyze(&request, provider, None, None),
        None => stabilization_analyzer::analyze(&request, &|f, h| clip.provide(f, h), None, None),
    }
}

fn analyze(
    clip: &SyntheticClip,
    options: AnalysisOptions,
    provider: Option<&FrameProvider<'_>>,
) -> AnalysisResult {
    try_analyze(clip, options, provider).expect("the analysis succeeds")
}

fn has(status: FrameStatus, flag: FrameStatus) -> bool {
    (status & flag).0 != 0
}

#[track_caller]
fn near(expected: f64, actual: f64, tolerance: f64) {
    assert!(
        (expected - actual).abs() <= tolerance,
        "expected {expected} +/- {tolerance}, got {actual}"
    );
}

fn max_abs(a: &[f64], b: &[f64], from: usize) -> f64 {
    let mut max = 0.0f64;
    for i in from..a.len() {
        max = max.max((a[i] - b[i]).abs());
    }

    max
}

fn status_of(result: &AnalysisResult) -> &[FrameStatus] {
    result.path.status().expect("an analysed path has a status")
}

fn path_error(result: &AnalysisResult, clip: &SyntheticClip) -> f64 {
    max_abs(result.path.path_pan(), &clip.true_path_pan, 0)
        .max(max_abs(result.path.path_tilt(), &clip.true_path_tilt, 0))
        .max(max_abs(result.path.path_roll(), &clip.true_path_roll, 0))
}

/// Ray pairs of an exact rotation, spread over the front hemisphere, with a little noise.
/// C# defaults: count 1500, noise 1e-4, seed 7.
fn pairs_of_with(previous_to_current: Mat3, count: usize, noise: f64, seed: i32) -> RayPairs {
    let mut random = DotNetRandom::new(seed);
    let mut pairs = RayPairs::new();
    let mut a = EyeKeypoints::new(count);
    let mut b = EyeKeypoints::new(count);
    for i in 0..count {
        let theta = cmath::acos(1.0 - random.next_double());
        let phi = random.next_double() * 2.0 * PI;
        let (x, y, z) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let (bx, by, bz) = previous_to_current.apply(x, y, z);
        a.rx[i] = x as f32;
        a.ry[i] = y as f32;
        a.rz[i] = z as f32;
        b.rx[i] = (bx + (random.next_double() - 0.5) * noise) as f32;
        b.ry[i] = (by + (random.next_double() - 0.5) * noise) as f32;
        b.rz[i] = bz as f32;
        pairs.add(&a, i, &b, i);
    }

    pairs
}

fn pairs_of(previous_to_current: Mat3) -> RayPairs {
    pairs_of_with(previous_to_current, 1500, 1e-4, 7)
}

/// `Solve(pairs, stages, pan, tilt, roll, residualLimitDegrees, pixelAngleRadians)`.
fn solve_limited(
    options: &AnalysisOptions,
    pairs: &RayPairs,
    stages: &[SearchStage],
    start: (f64, f64, f64),
    residual_limit_degrees: f64,
    pixel_angle_radians: f64,
) -> SolveResult {
    let limits = SolveLimits {
        residual_limit_degrees,
        pixel_angle_radians,
        ..SolveLimits::default()
    };
    RotationSolver::new(options).solve(pairs, stages, start.0, start.1, start.2, &limits)
}

fn adapted_60(options: &AnalysisOptions) -> AdaptedParameters {
    AdaptedParameters::compute(options, 60000.0 / 1001.0).expect("valid frame rate")
}

fn ungated(options: AnalysisOptions) -> AnalysisOptions {
    AnalysisOptions {
        max_residual_to_radius_ratio: f64::INFINITY,
        max_scatter_pixels: f64::INFINITY,
        max_motion_error_degrees: f64::INFINITY,
        ..options
    }
}

fn provided(clip: &SyntheticClip, f: i32, h: i32) -> Result<StereoLumaFrame, ProviderError> {
    Ok(clip
        .provide(f, h)?
        .expect("the synthetic clip delivers every frame"))
}

#[track_caller]
fn assert_invalid_data<T>(result: Result<T, StabilizerError>) -> String {
    match result {
        Err(StabilizerError::InvalidData(message)) => message,
        Err(other) => panic!("expected InvalidData, got {other:?}"),
        Ok(_) => panic!("expected InvalidData, got a result"),
    }
}

#[track_caller]
fn assert_argument<T>(result: Result<T, StabilizerError>) -> String {
    match result {
        Err(StabilizerError::Argument(message)) => message,
        Err(other) => panic!("expected Argument, got {other:?}"),
        Ok(_) => panic!("expected Argument, got a result"),
    }
}

#[track_caller]
fn assert_out_of_range<T>(result: Result<T, StabilizerError>) {
    match result {
        Err(StabilizerError::ArgumentOutOfRange(_)) => {}
        Err(other) => panic!("expected ArgumentOutOfRange, got {other:?}"),
        Ok(_) => panic!("expected ArgumentOutOfRange, got a result"),
    }
}

#[track_caller]
fn assert_canceled<T>(result: Result<T, StabilizerError>) {
    match result {
        Err(StabilizerError::Canceled) => {}
        Err(other) => panic!("expected Canceled, got {other:?}"),
        Ok(_) => panic!("expected Canceled, got a result"),
    }
}

// =====================================================================================
// Defect 1: noise-only / very-low-texture frames never failed and reported random motion
// =====================================================================================

#[test]
fn defect01_noise_only_frames_fail_and_get_zero_motion() {
    // A flat grey scene: everything the detector finds is sensor noise.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        texture_contrast: 0.0,
        read_noise: 0.01,
        ..still(30)
    }));
    let result = analyze(&clip, options(8), None);
    let status = status_of(&result);
    let min_matches = *result.match_counts.iter().skip(1).min().unwrap();
    let max_matches = *result.match_counts.iter().skip(1).max().unwrap();
    let residuals = &result.median_residual_degrees[1..];
    println!(
        "matches {min_matches}..{max_matches}, residual {:.2}..{:.2} deg",
        residuals.iter().copied().fold(f64::INFINITY, f64::min),
        residuals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    );

    // The frames DO yield chance matches, far more than MinMatches: only the quality gate can reject them.
    assert!(
        min_matches > 100,
        "the scene must produce chance matches for this test to mean anything"
    );
    assert!(status.iter().skip(1).all(|s| has(*s, FrameStatus::FAILED)));
    assert!(result.path.path_pan().iter().all(|v| *v == 0.0));
    assert!(result.path.path_tilt().iter().all(|v| *v == 0.0));
    assert!(result.path.path_roll().iter().all(|v| *v == 0.0));
    assert!(result.chained_motion_pan.iter().all(|v| *v == 0.0));
    // The diagnostics still tell why: residual of chance matches, several degrees.
    for v in residuals {
        assert!(*v > 1.65, "residual {v}");
    }

    assert!(status
        .iter()
        .filter(|s| has(**s, FrameStatus::DRIFT_ANCHOR))
        .all(|s| has(*s, FrameStatus::DRIFT_FAILED)));

    // What the gate prevents (the former behaviour): random motion on a static camera.
    let free = analyze(&clip, ungated(options(8)), None);
    let wander = free
        .chained_motion_pan
        .iter()
        .chain(&free.chained_motion_tilt)
        .chain(&free.chained_motion_roll)
        .map(|v| v.abs())
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "without the gate: largest reported one-frame motion {wander:.3} deg on a static camera"
    );
    assert!(
        wander > 0.05,
        "without the gate the static noise scene reports motion {wander}"
    );
}

#[test]
fn defect01_weak_but_real_texture_is_still_tracked() {
    // Texture at 3 % contrast under 1 % read noise: the gate must not throw away real, if noisy, matches.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        texture_contrast: 0.03,
        read_noise: 0.01,
        ..small(30)
    }));
    let result = analyze(&clip, options(8), None);
    assert!(!status_of(&result)
        .iter()
        .any(|s| has(*s, FrameStatus::FAILED)));
    let worst = max_abs(&result.chained_motion_pan, &clip.true_motion_pan, 1)
        .max(max_abs(
            &result.chained_motion_tilt,
            &clip.true_motion_tilt,
            1,
        ))
        .max(max_abs(
            &result.chained_motion_roll,
            &clip.true_motion_roll,
            1,
        ));
    println!(
        "3 % contrast: residual {:.2} deg, worst one-frame error {worst:.4} deg",
        result.median_residual_degrees[1..]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    );
    assert!(worst < 0.05, "worst one-frame error {worst}");
}

#[test]
fn defect01_solver_rejects_chance_matches() {
    // Matches scattered uniformly inside the search radius: no rotation explains them.
    let mut random = DotNetRandom::new(11);
    let mut pairs = RayPairs::new();
    let mut a = EyeKeypoints::new(600);
    let mut b = EyeKeypoints::new(600);
    const RADIUS: f64 = 5.5 * DEG;
    for i in 0..600 {
        let theta = cmath::acos(1.0 - 0.8 * random.next_double());
        let phi = random.next_double() * 2.0 * PI;
        let (x, y, z) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let bx = x + (random.next_double() * 2.0 - 1.0) * RADIUS;
        let by = y + (random.next_double() * 2.0 - 1.0) * RADIUS;
        let bz = z;
        let length = (bx * bx + by * by + bz * bz).sqrt();
        (a.rx[i], a.ry[i], a.rz[i]) = (x as f32, y as f32, z as f32);
        (b.rx[i], b.ry[i], b.rz[i]) = (
            (bx / length) as f32,
            (by / length) as f32,
            (bz / length) as f32,
        );
        pairs.add(&a, i, &b, i);
    }

    let options = options(8);
    let adapted = adapted_60(&options);
    let gated = solve_limited(
        &options,
        &pairs,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        options.max_residual_to_radius_ratio * 5.5,
        0.2 * DEG,
    );
    assert!(!gated.ok);
    assert_eq!(0.0, gated.pan);
    assert_eq!(600, gated.matches);
    assert!(
        gated.median_residual_degrees > 1.65,
        "residual {}",
        gated.median_residual_degrees
    );
    // without a limit the same pairs "solve"
    assert!(
        RotationSolver::new(&options)
            .solve_default(&pairs, &adapted.stages, 0.0, 0.0, 0.0)
            .ok
    );
}

// =====================================================================================
// Defect 2: the long-baseline (drift) solve was accepted without any quality check
// =====================================================================================

#[test]
fn defect02_a_garbage_drift_solve_is_rejected_and_the_path_stays_right() {
    // Roll of 4 degrees per frame = 40 degrees per drift span: the descriptor is not rotation
    // invariant, the long match is wrong. Refinement left free, as in the reviewed build.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        roll_rate_degrees_per_frame: 4.0,
        ..still(41)
    }));
    let base = AnalysisOptions {
        confine_refinement_to_stage_range: false,
        ..options(8)
    };
    let on = analyze(&clip, base.clone(), None);
    let off = analyze(
        &clip,
        AnalysisOptions {
            drift_offset_span: 0,
            ..base.clone()
        },
        None,
    );
    let status = status_of(&on);
    let anchors: Vec<usize> = (0..41)
        .filter(|f| has(status[*f], FrameStatus::DRIFT_ANCHOR))
        .collect();
    println!(
        "drift residuals: {}; failed: {}",
        anchors
            .iter()
            .map(|f| format!("{:.2}", on.drift_median_residual_degrees[*f]))
            .collect::<Vec<_>>()
            .join(" "),
        anchors
            .iter()
            .map(|f| has(status[*f], FrameStatus::DRIFT_FAILED).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    );
    assert_eq!(4, anchors.len());
    assert_equal_precision(-160.0, clip.true_path_roll[40], 6);

    // The long solves are garbage (residual of several degrees) and every one is flagged as failed.
    for &f in &anchors {
        assert!(
            on.drift_match_counts[f] > 100,
            "the long match must produce matches for this test to mean anything"
        );
        assert!(
            on.drift_median_residual_degrees[f] > 2.25,
            "anchor {f}: residual {}",
            on.drift_median_residual_degrees[f]
        );
        assert!(
            has(status[f], FrameStatus::DRIFT_FAILED),
            "anchor {f}: residual {} accepted",
            on.drift_median_residual_degrees[f]
        );
    }

    // Pure roll: the true path is the plain running sum. The drift step must not spoil the path.
    let error_on = path_error(&on, &clip);
    let error_off = path_error(&off, &clip);
    println!("path error with drift step {error_on:.4} deg, without {error_off:.4} deg");
    assert!(error_off < 0.05, "frame-to-frame path error {error_off}");
    assert_equal_precision(error_off, error_on, 12);

    // The gate switched off = the reviewed behaviour: the same long solves are accepted and spoil the path.
    let free = analyze(&clip, ungated(base), None);
    let error_ungated = path_error(&free, &clip);
    println!("path error with the gate off {error_ungated:.4} deg");
    assert!(
        error_ungated > 0.2 && error_ungated > 5.0 * error_on,
        "ungated {error_ungated}, gated {error_on}"
    );
}

#[test]
fn defect02_a_drift_solve_stays_within_the_long_stage_range_of_the_chained_motion() {
    // The matches say (1, 2, 5.5); the chained motion says (1, 2, 3). opt_long has range 1 degree.
    let options = options(8);
    let adapted = adapted_60(&options);
    let pairs = pairs_of(motion_model::previous_to_current(1.0, 2.0, 5.5, None));
    let confined = solve_limited(
        &options,
        &pairs,
        &adapted.long_stages,
        (1.0, 2.0, 3.0),
        f64::INFINITY,
        0.05 * DEG,
    );
    assert!(confined.ok);
    assert!(confined.at_limit);
    assert!(
        (confined.pan - 1.0).abs() <= 1.0 + 1e-6
            && (confined.tilt - 2.0).abs() <= 1.0 + 1e-6
            && (confined.roll - 3.0).abs() <= 1.0 + 1e-6,
        "{} {} {}",
        confined.pan,
        confined.tilt,
        confined.roll
    );
    near(4.0, confined.roll, 1e-6);
    // ... and it is a failure when what remains unexplained (1.5 degrees of roll) exceeds the residual limit.
    assert!(
        confined.median_residual_degrees > 0.5,
        "residual {}",
        confined.median_residual_degrees
    );
    assert!(
        !solve_limited(
            &options,
            &pairs,
            &adapted.long_stages,
            (1.0, 2.0, 3.0),
            0.5,
            0.05 * DEG
        )
        .ok
    );

    let unconfined = AnalysisOptions {
        confine_refinement_to_stage_range: false,
        ..options
    };
    let free = solve_limited(
        &unconfined,
        &pairs,
        &adapted.long_stages,
        (1.0, 2.0, 3.0),
        f64::INFINITY,
        0.05 * DEG,
    );
    assert!(free.ok);
    assert!(!free.at_limit);
    near(5.5, free.roll, 0.01);
}

// =====================================================================================
// Defect 3: no plausibility bound on a solved motion; picture size never checked
// =====================================================================================

#[test]
fn defect03_a_solved_motion_cannot_exceed_the_searched_range() {
    let options = options(8);
    let adapted = adapted_60(&options);
    // note 05 4.4a at 59.94 fps: grid stages +/-1.998 / 1.998 / 1.4985, refinement range 1.0 / 1.0 / 0.7
    let (limit_pan, limit_tilt, limit_roll) = (
        adapted.max_det_pan + 1.0,
        adapted.max_det_tilt + 1.0,
        adapted.max_det_roll + 0.7,
    );
    assert_equal_precision(2.998, limit_pan, 3);
    assert_equal_precision(2.1985, limit_roll, 4);
    let unconfined = AnalysisOptions {
        confine_refinement_to_stage_range: false,
        ..options.clone()
    };
    for (pan, tilt, roll) in [
        (7.0, 0.0, 0.0),
        (0.0, -6.0, 0.0),
        (0.0, 0.0, 5.0),
        (4.0, 4.0, 3.0),
        (-2.5, 1.0, 0.5),
    ] {
        let pairs = pairs_of(motion_model::previous_to_current(pan, tilt, roll, None));
        let result = solve_limited(
            &options,
            &pairs,
            &adapted.stages,
            (0.0, 0.0, 0.0),
            f64::INFINITY,
            0.05 * DEG,
        );
        assert!(
            result.pan.abs() <= limit_pan + 1e-6
                && result.tilt.abs() <= limit_tilt + 1e-6
                && result.roll.abs() <= limit_roll + 1e-6,
            "true ({pan}, {tilt}, {roll}) -> ({}, {}, {})",
            result.pan,
            result.tilt,
            result.roll
        );
        let beyond: bool =
            f64::abs(pan) > limit_pan || f64::abs(tilt) > limit_tilt || f64::abs(roll) > limit_roll;
        if beyond {
            assert!(
                !result.ok || result.at_limit,
                "true ({pan}, {tilt}, {roll}) must fail or be flagged as saturated"
            );
        } else {
            assert!(result.ok && !result.at_limit);
            near(pan, result.pan, 0.01);
            near(tilt, result.tilt, 0.01);
            near(roll, result.roll, 0.01);
        }

        // the OPEN alternative: an unconfined refinement follows the motion
        let free = solve_limited(
            &unconfined,
            &pairs,
            &adapted.stages,
            (0.0, 0.0, 0.0),
            f64::INFINITY,
            0.05 * DEG,
        );
        assert!(free.ok);
        near(pan, free.pan, 0.01);
        near(roll, free.roll, 0.01);
    }
}

#[test]
fn defect03_fast_motion_is_reported_as_saturated_or_failed_never_beyond_the_range() {
    // 2.6 degrees of roll per frame at 59.94 fps: above the 2.1985 degrees the search can return.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        roll_rate_degrees_per_frame: 2.6,
        ..still(21)
    }));
    let result = analyze(&clip, options(8), None);
    let status = status_of(&result);
    for f in 1..21 {
        assert!(
            result.chained_motion_roll[f].abs() <= 2.1985 + 1e-6,
            "frame {f}: {}",
            result.chained_motion_roll[f]
        );
        assert!(
            has(status[f], FrameStatus::FAILED) || has(status[f], FrameStatus::SATURATED),
            "frame {f}: {:?}",
            status[f]
        );
    }

    assert!(status.iter().any(|s| has(*s, FrameStatus::SATURATED)));
    // 1.5 degrees per frame is inside the range: exact, not flagged.
    let slow = SyntheticClip::new(Some(SyntheticOptions {
        roll_rate_degrees_per_frame: 1.5,
        ..still(21)
    }));
    let fine = analyze(&slow, options(8), None);
    assert!(!status_of(&fine)
        .iter()
        .any(|s| has(*s, FrameStatus::SATURATED) || has(*s, FrameStatus::FAILED)));
    assert!(max_abs(fine.path.path_roll(), &slow.true_path_roll, 0) < 0.02);
}

#[test]
fn defect03_pictures_of_the_wrong_size_are_refused() {
    let clip = SyntheticClip::new(Some(small(12)));
    // odd frames at half resolution with scale 2: geometrically "correct", but not what was asked for
    fn half(image: &LumaImage) -> Result<LumaImage, StabilizerError> {
        let (w, hh) = ((image.width / 2) as usize, (image.height / 2) as usize);
        let stride = image.width as usize;
        let mut pixels = vec![0f32; w * hh];
        for y in 0..hh {
            for x in 0..w {
                let o = 2 * y * stride + 2 * x;
                pixels[y * w + x] = (image.pixels[o]
                    + image.pixels[o + 1]
                    + image.pixels[o + stride]
                    + image.pixels[o + stride + 1])
                    / 4.0;
            }
        }

        LumaImage::new(
            w as i32,
            hh as i32,
            pixels,
            image.origin_x,
            image.origin_y,
            image.scale * 2.0,
        )
    }

    let alternating = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        let full = provided(&clip, f, h)?;
        if f % 2 == 0 {
            return Ok(Some(full));
        }

        Ok(Some(StereoLumaFrame::new(
            half(&full.left)?,
            half(&full.right)?,
        )))
    };

    let message = assert_invalid_data(try_analyze(&clip, options(8), Some(&alternating)));
    assert!(message.contains("Frame 1"), "{message}");
    assert!(message.contains("1080"), "{message}");

    // right height, but a different width than the frames before
    let narrow = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        let full = provided(&clip, f, h)?;
        if f != 5 {
            return Ok(Some(full));
        }

        let left = LumaImage::new(
            full.left.width - 8,
            full.left.height,
            full.left.pixels.clone(),
            full.left.origin_x,
            0.0,
            1.0,
        )?;
        Ok(Some(StereoLumaFrame {
            left: Arc::new(left),
            right: full.right.clone(),
        }))
    };

    let message = assert_invalid_data(try_analyze(&clip, options(8), Some(&narrow)));
    assert!(message.contains("Frame 5"), "{message}");
    // tiny pictures
    let tiny = |_f: i32, _h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        Ok(Some(StereoLumaFrame::new(
            LumaImage::new(40, 40, vec![0f32; 1600], 1024.0, 0.0, 1.0)?,
            LumaImage::new(40, 40, vec![0f32; 1600], 0.0, 0.0, 1.0)?,
        )))
    };
    assert_invalid_data(try_analyze(&clip, options(8), Some(&tiny)));
}

// =====================================================================================
// Defect 4: NaN pixels silently biased the motion towards zero
// =====================================================================================

#[test]
fn defect04_scattered_non_finite_pixels_do_not_change_the_motion() {
    let clip = SyntheticClip::new(Some(small(30)));
    let clean = analyze(&clip, options(8), None);
    let spoiled_provider = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        let mut frame = provided(&clip, f, h)?;
        let left = Arc::make_mut(&mut frame.left);
        let right = Arc::make_mut(&mut frame.right);
        for i in (0..left.pixels.len()).step_by(100) {
            left.pixels[i] = f32::NAN; // 1 % of the picture, the same positions in every frame
            right.pixels[i + 1] = if i % 300 == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            };
        }

        Ok(Some(frame))
    };

    let spoiled = analyze(&clip, options(8), Some(&spoiled_provider));
    assert!(!status_of(&spoiled)
        .iter()
        .any(|s| has(*s, FrameStatus::FAILED)));
    let difference = max_abs(spoiled.path.path_pan(), clean.path.path_pan(), 0)
        .max(max_abs(spoiled.path.path_tilt(), clean.path.path_tilt(), 0))
        .max(max_abs(spoiled.path.path_roll(), clean.path.path_roll(), 0));
    let travelled = clean
        .path
        .path_pan()
        .iter()
        .map(|v| v.abs())
        .fold(f64::NEG_INFINITY, f64::max);
    println!("path with 1 % non-finite pixels differs from the clean path by at most {difference:.4} deg (pan travels {travelled:.2} deg)");
    assert!(travelled > 0.3);
    assert!(difference < 0.02, "difference {difference}");
}

#[test]
fn defect04_a_non_finite_area_gives_no_keypoints_and_too_many_bad_pixels_fail_the_frame() {
    let clip = SyntheticClip::new(Some(small(12)));
    let options = options(8);
    let detector = KeypointDetector::new(&options, None).unwrap();
    let projection = EyeProjection::new(&clip.lens().left).unwrap();
    let frame = clip.provide(3, 1080).unwrap().unwrap();
    let image: &LumaImage = &frame.left;
    let all = detector.detect(image, &projection);
    let width = image.width as usize;

    // a block of NaN in the middle (1.5 % of the picture)
    let mut pixels = image.pixels.clone();
    let (x0, x1, y0, y1) = (450usize, 574usize, 480usize, 604usize);
    for y in y0..=y1 {
        pixels[y * width + x0..y * width + x1 + 1].fill(f32::NAN);
    }

    let with = |pixels: Vec<f32>| {
        LumaImage::new(
            image.width,
            image.height,
            pixels,
            image.origin_x,
            image.origin_y,
            image.scale,
        )
        .unwrap()
    };
    let holed = detector.detect(&with(pixels), &projection);
    assert!(holed.count > all.count / 2);
    let reach = (options.patch_size / 2 + 5) as f64;
    for i in 0..holed.count {
        let (kx, ky) = (
            (holed.x[i] as f64).round_ties_even(),
            (holed.y[i] as f64).round_ties_even(),
        );
        let near = kx >= x0 as f64 - reach
            && kx <= x1 as f64 + reach
            && ky >= y0 as f64 - reach
            && ky <= y1 as f64 + reach;
        assert!(
            !near,
            "keypoint at {}, {} touches the non-finite block",
            holed.x[i], holed.y[i]
        );
    }

    assert!((0..all.count).any(|i| all.x[i] > x0 as f32
        && all.x[i] < x1 as f32
        && all.y[i] > y0 as f32
        && all.y[i] < y1 as f32));

    // more than MaxInvalidPixelFraction (5 %) non-finite: the picture is not analysed at all
    let mut bad = image.pixels.clone();
    for i in (0..bad.len()).step_by(10) {
        bad[i] = f32::NAN;
    }

    assert_eq!(0, detector.detect(&with(bad), &projection).count);

    // the repair itself: an isolated NaN becomes the mean of its neighbours and is not a hole
    let tiny = [1f32, 2.0, 3.0, 4.0, f32::NAN, 6.0, 7.0, 8.0, 9.0];
    assert_eq!(1, KeypointDetector::count_non_finite(&tiny, 9));
    let (repaired, hole) = KeypointDetector::repair(&tiny, 3, 3);
    assert!(hole.is_none());
    assert_eq!(5.0f32, repaired[4]);
    assert!(tiny[4].is_nan()); // the caller's picture is not modified
}

// =====================================================================================
// Defect 5: accuracy figures were quoted for the easiest texture only
// =====================================================================================

#[test]
fn defect05_accuracy_holds_on_both_textures() {
    for texture in [SyntheticTexture::Blocks, SyntheticTexture::Fractal] {
        let clip = SyntheticClip::new(Some(SyntheticOptions {
            texture,
            ..small(150)
        }));
        let (report, _) = synthetic_benchmark::run(&clip, Some(options(8)), None, None).unwrap();
        println!("{texture:?}\n{report}");
        assert_eq!(0, report.failed_frames);
        assert_eq!(0, report.failed_anchors);
        assert_eq!(0, report.saturated_frames);
        assert!(
            report.chained_pan.max < 0.01
                && report.chained_tilt.max < 0.01
                && report.chained_roll.max < 0.01,
            "raw frame-to-frame error"
        );
        assert!(
            report.drift_max_pan < 0.03
                && report.drift_max_tilt < 0.03
                && report.drift_max_roll < 0.03,
            "accumulated error"
        );
    }
}

#[test]
fn defect05_the_fractal_texture_is_a_different_and_softer_scene() {
    let left_of = |options: SyntheticOptions| -> Arc<LumaImage> {
        SyntheticClip::new(Some(options))
            .provide(0, 1080)
            .unwrap()
            .unwrap()
            .left
    };
    let blocks = left_of(small(1));
    let fractal = left_of(SyntheticOptions {
        texture: SyntheticTexture::Fractal,
        ..small(1)
    });
    fn edge_energy(image: &LumaImage) -> f64 {
        // share of strong horizontal steps (more than 0.1 of full scale between neighbours) in the picture centre
        let width = image.width as usize;
        let (mut strong, mut total) = (0, 0);
        for y in 300..780 {
            for x in 300..720 {
                total += 1;
                if (image.pixels[y * width + x + 1] - image.pixels[y * width + x]).abs() > 0.1f32 {
                    strong += 1;
                }
            }
        }

        strong as f64 / total as f64
    }

    let (sharp_blocks, sharp_fractal) = (edge_energy(&blocks), edge_energy(&fractal));
    println!("share of strong steps: blocks {sharp_blocks:.4}, fractal {sharp_fractal:.4}");
    assert!(
        sharp_fractal < 0.25 * sharp_blocks,
        "blocks {sharp_blocks}, fractal {sharp_fractal}"
    );
    // and it has texture: contrast 0 makes the same scene flat
    let flat = left_of(SyntheticOptions {
        texture: SyntheticTexture::Fractal,
        texture_contrast: 0.0,
        read_noise: 0.0,
        shot_noise: 0.0,
        ..small(1)
    });
    assert_equal_precision(
        0.18f32 as f64,
        flat.pixels[540 * flat.width as usize + 512] as f64,
        5,
    );
}

// =====================================================================================
// Defect 6: the one-frame solve read sub-pixel motion low
// =====================================================================================

#[test]
fn defect06_sub_pixel_fit_is_exact_on_a_bell_shaped_peak() {
    // Corner responses fall off like a narrow bell. The fit must return the true offset; a plain
    // parabola through the same three samples returns less (the former behaviour).
    for sigma in [0.6f64, 0.85, 1.2] {
        for offset in [-0.45f64, -0.2, 0.0, 0.1, 0.3, 0.49] {
            let sample = |x: f64| -> f32 {
                (5000.0 * cmath::exp(-(x - offset) * (x - offset) / (2.0 * sigma * sigma))) as f32
            };
            let (before, centre, after) = (sample(-1.0), sample(0.0), sample(1.0));
            assert_equal_precision(
                offset,
                KeypointDetector::parabola(before, centre, after) as f64,
                3,
            );
            // C#: float arithmetic, then widened (0.5 * float is a double product).
            let plain = 0.5 * (before - after) as f64 / (before - 2.0 * centre + after) as f64;
            if sigma < 0.9 && offset.abs() > 0.15 && offset.abs() < 0.4 {
                assert!(
                    plain.abs() < 0.93 * offset.abs(),
                    "sigma {sigma}, offset {offset}: plain parabola {plain}"
                );
            }
        }
    }

    // not positive everywhere: plain parabola, still bounded
    assert_eq!(0.0f32, KeypointDetector::parabola(-3.0, 10.0, -3.0));
    let bounded = KeypointDetector::parabola(-1.0, 10.0, 9.5);
    assert!((0f32..=0.5f32).contains(&bounded), "{bounded}");
}

#[test]
fn defect06_slow_constant_pan_is_not_read_low_without_the_drift_step() {
    for (texture, rate) in [
        (SyntheticTexture::Blocks, 0.05),
        (SyntheticTexture::Fractal, 0.05),
        (SyntheticTexture::Blocks, 0.10),
    ] {
        // 0.05 degrees per frame is a quarter of a pixel at this size (0.196 degrees per pixel).
        let clip = SyntheticClip::new(Some(SyntheticOptions {
            texture,
            pan_rate_degrees_per_frame: rate,
            ..still(41)
        }));
        let result = analyze(
            &clip,
            AnalysisOptions {
                drift_offset_span: 0,
                ..options(8)
            },
            None,
        );
        let mean = result.chained_motion_pan[1..].iter().sum::<f64>() / 40.0;
        let scale_error = mean / rate - 1.0;
        println!(
            "{texture:?}, {rate} deg/frame: mean one-frame pan {mean:.5} ({:.2} %), path[40] {:.4} of {}",
            scale_error * 100.0,
            result.path.path_pan()[40],
            rate * 40.0
        );
        assert_equal_precision(rate * 40.0, clip.true_path_pan[40], 9);
        // the reviewed build read -5.8 % on the review's scene at 0.05 deg/frame; what remains is stated in the README
        assert!(scale_error.abs() < 0.03, "scale error {scale_error}");
    }
}

// =====================================================================================
// Defect 7: PathSmoother silently hid NaN
// =====================================================================================

#[test]
fn defect07_a_path_with_a_non_finite_sample_is_refused_not_smoothed_away() {
    let mut pan = vec![0.0f64; 700];
    pan[5] = f64::NAN;
    let message = assert_argument(Trajectory::from_path(
        60000,
        1001,
        pan.clone(),
        vec![0.0; 700],
        vec![0.0; 700],
    ));
    assert!(message.contains("pathPan[5]"), "{message}");
    pan[5] = f64::INFINITY;
    assert_argument(Trajectory::from_path(
        60000,
        1001,
        vec![0.0; 700],
        pan,
        vec![0.0; 700],
    ));
    // a correction may be undefined (NaN) but never infinite
    let with_correction = |correction_pan: Vec<f64>| {
        Trajectory::new(
            60000,
            1001,
            vec![0.0; 2],
            vec![0.0; 2],
            vec![0.0; 2],
            Some(correction_pan),
            None,
            None,
            CorrectionStrength::None,
            None,
        )
    };
    assert_argument(with_correction(vec![0.0, f64::NEG_INFINITY]));
    let undefined = with_correction(vec![0.0, f64::NAN]).unwrap();
    assert_eq!(1, undefined.first_undefined_correction());
}

#[test]
fn defect07_zero_weight_sum_gives_the_literal_nan_or_zero_by_option() {
    // A path that alternates between +2000 and -2000 degrees: every sample is 2000 degrees from the
    // 2-second mean, every weight exp(-k d^2) underflows, the note's formula reads 0 / 0.
    let n = 700;
    let pan: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 2000.0 } else { -2000.0 })
        .collect();
    let tilt: Vec<f64> = (0..n).map(|i| cmath::sin(i as f64 * 0.05)).collect();
    let path = Trajectory::from_path(60000, 1001, pan, tilt, vec![0.0; n]).unwrap();

    let literal = path_smoother::smooth(&path, CorrectionStrength::Standard, None).unwrap();
    assert!(literal.correction_pan().iter().all(|v| v.is_nan()));
    assert!(literal.correction_tilt().iter().all(|v| v.is_finite()));
    assert_eq!(0, literal.first_undefined_correction());
    // nothing downstream uses an undefined correction silently
    let message = assert_argument(stabilization_application::build(&literal, None));
    assert!(message.contains("undefined"), "{message}");
    let mut stream: Vec<u8> = Vec::new();
    assert_argument(trajectory_file::write_to(&mut stream, &literal));

    let zero_options = SmoothingOptions {
        zero_weight_sum: ZeroWeightBehaviour::ZeroCorrection,
        ..SmoothingOptions::default()
    };
    let zero =
        path_smoother::smooth(&path, CorrectionStrength::Standard, Some(&zero_options)).unwrap();
    assert!(zero.correction_pan().iter().all(|v| *v == 0.0));
    assert_eq!(literal.correction_tilt(), zero.correction_tilt());
    assert_eq!(-1, zero.first_undefined_correction());

    // the box filter has no weights and stays finite
    let boxed =
        path_smoother::smooth(&path, CorrectionStrength::PrioritizeStability, None).unwrap();
    assert!(boxed.correction_pan().iter().all(|v| v.is_finite()));
}

// =====================================================================================
// Defect 8 / 9: reference cache scan: phantoms in zero regions, N = 0, short untagged payloads
// =====================================================================================

fn payload(n: usize, value: impl Fn(usize, usize) -> f64) -> Vec<u8> {
    let mut payload = vec![0u8; 8 + 48 * n];
    payload[..8].copy_from_slice(&(n as i64).to_le_bytes());
    for i in 0..n {
        for k in 0..6 {
            let at = 8 + 48 * i + 8 * k;
            payload[at..at + 8].copy_from_slice(&value(i, k).to_le_bytes());
        }
    }

    payload
}

const MINIMUM: i32 = reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES;

#[test]
fn defect08_zero_filled_regions_are_not_trajectories() {
    let mut megabyte = vec![0u8; 1 << 20];
    megabyte[1000] = 0x08; // int64 at offset 999 reads as 2048
    assert!(
        reference_cache_reader::scan(&megabyte, 60000, 1001, None, MINIMUM)
            .unwrap()
            .is_empty()
    );
    let mut small = vec![0u8; 4096];
    small[100] = 20; // int64 at offset 100 reads as 20
    assert!(
        reference_cache_reader::scan(&small, 60000, 1001, None, MINIMUM)
            .unwrap()
            .is_empty()
    );
    assert!(
        reference_cache_reader::scan(&small, 60000, 1001, Some(20), MINIMUM)
            .unwrap()
            .is_empty()
    );
    // one stray plausible value does not make a zero region a trajectory either
    small[108 + 48 * 3..108 + 48 * 3 + 8].copy_from_slice(&2.0f64.to_le_bytes());
    assert!(
        reference_cache_reader::scan(&small, 60000, 1001, None, MINIMUM)
            .unwrap()
            .is_empty()
    );

    // a real payload after a zero-filled region is still found
    let payload = payload(40, |i, k| (0.01 * i as f64 + k as f64) as f32 as f64);
    let mut file = vec![0u8; 5000 + payload.len() + 300];
    file[5000..5000 + payload.len()].copy_from_slice(&payload);
    let chunks = reference_cache_reader::scan(&file, 60000, 1001, None, MINIMUM).unwrap();
    assert_eq!(1, chunks.len());
    let chunk = &chunks[0];
    assert_eq!(5000, chunk.payload_offset);
    assert_eq!(40, chunk.trajectory.frame_count());
    assert_eq!(3.0, chunk.trajectory.path_pan()[0]);
}

#[test]
fn defect09_empty_payload_file_is_read_and_short_untagged_payloads_need_a_hint() {
    let folder = std::env::temp_dir().join(format!(
        "doublefish-stab-tests-{}-{:?}-regression09",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&folder).unwrap();
    let in_folder = || {
        // a valid payload with N = 0: eight zero bytes
        let empty = folder.join("empty.EVUL");
        std::fs::write(&empty, [0u8; 8]).unwrap();
        let chunks = reference_cache_reader::read_file(&empty, 60000, 1001, None, MINIMUM).unwrap();
        assert_eq!(1, chunks.len());
        assert_eq!(0, chunks[0].trajectory.frame_count());
        assert_eq!(
            0,
            reference_cache_reader::read_payload(&[0u8; 8], 60000, 1001, None, Some("Stab"))
                .unwrap()
                .frame_count()
        );

        // a bare all-zero payload file of 3 frames is a file of exactly that shape: read as it is
        let zeros = folder.join("zeros.EVUL");
        std::fs::write(&zeros, payload(3, |_, _| 0.0)).unwrap();
        let chunks = reference_cache_reader::read_file(&zeros, 60000, 1001, None, MINIMUM).unwrap();
        assert_eq!(1, chunks.len());
        assert_eq!(3, chunks[0].trajectory.frame_count());
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(in_folder));
    std::fs::remove_dir_all(&folder).unwrap();
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }

    // five untagged frames between junk: not found by default (documented), found with a hint
    let payload = payload(5, |i, k| (1.5 + i as f64 + 0.1 * k as f64) as f32 as f64);
    let mut random = DotNetRandom::new(3);
    let mut junk = vec![0u8; 333];
    random.next_bytes(&mut junk);
    let file: Vec<u8> = [junk.as_slice(), payload.as_slice(), junk.as_slice()].concat();
    assert!(
        reference_cache_reader::scan(&file, 60000, 1001, None, MINIMUM)
            .unwrap()
            .is_empty()
    );
    assert_eq!(8, reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES);
    let hinted = reference_cache_reader::scan(&file, 60000, 1001, Some(5), MINIMUM).unwrap();
    assert_eq!(1, hinted.len());
    assert_eq!(333, hinted[0].payload_offset);
    let lowered = reference_cache_reader::scan(&file, 60000, 1001, None, 5).unwrap();
    assert_eq!(1, lowered.len());
    assert_eq!(5, lowered[0].trajectory.frame_count());
    assert_out_of_range(reference_cache_reader::scan(&file, 60000, 1001, None, 0));
}

// =====================================================================================
// Defect 10: own cache format had no integrity check
// =====================================================================================

fn sample(n: usize) -> Trajectory {
    let mut random = DotNetRandom::new(3);
    let mut v = || -> Vec<f64> { (0..n).map(|_| (random.next_double() - 0.5) * 4.0).collect() };
    let mut status = vec![FrameStatus::OK; n];
    status[5] = FrameStatus::FAILED;
    status[n - 1] = FrameStatus::DRIFT_ANCHOR | FrameStatus::LARGE_MOTION | FrameStatus::SATURATED;
    // C# argument order: path pan, tilt, roll, then correction pan, tilt, roll.
    let (pp, pt, pr) = (v(), v(), v());
    let (cp, ct, cr) = (v(), v(), v());
    Trajectory::new(
        60000,
        1001,
        pp,
        pt,
        pr,
        Some(cp),
        Some(ct),
        Some(cr),
        CorrectionStrength::Standard,
        Some(status),
    )
    .unwrap()
}

fn reseal(file: &mut [u8]) {
    let crc = trajectory_file::crc32(file, Some(40));
    file[40..44].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn defect10_own_format_detects_every_kind_of_damage() {
    let t = sample(1050);
    let good = trajectory_file::to_bytes(&t).unwrap();
    assert_eq!(2u32, u32::from_le_bytes(good[8..12].try_into().unwrap()));
    assert_eq!(64 + 49 * 1050, good.len());
    assert_eq!(
        t.status(),
        trajectory_file::from_bytes(&good).unwrap().status()
    );
    assert_eq!(0xCBF4_3926u32, trajectory_file::crc32(b"123456789", None)); // the CRC-32 check value

    let damaged = |change: &dyn Fn(&mut Vec<u8>), sealed: bool| -> Vec<u8> {
        let mut copy = good.clone();
        change(&mut copy);
        if sealed {
            reseal(&mut copy);
        }

        copy
    };
    let read = |bytes: Vec<u8>| trajectory_file::from_bytes(&bytes);

    // the review's cases; "resealed" = with a valid checksum, so the structural check itself is tested
    for sealed in [false, true] {
        // frame count shortened
        assert_invalid_data(read(damaged(
            &|b| b[16..24].copy_from_slice(&1049i64.to_le_bytes()),
            sealed,
        )));
        // unknown flag bits
        assert_invalid_data(read(damaged(
            &|b| b[36..40].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes()),
            sealed,
        )));
        assert_invalid_data(read(damaged(
            &|b| b[36..40].copy_from_slice(&3u32.to_le_bytes()),
            sealed,
        )));
        // reserved byte
        assert_invalid_data(read(damaged(&|b| b[50] = 1, sealed)));
        assert_invalid_data(read(damaged(
            &|b| {
                let at = 64 + 48 * 7 + 24;
                b[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes())
            },
            sealed,
        )));
        assert_invalid_data(read(damaged(
            &|b| {
                let at = 64 + 48 * 7;
                b[at..at + 8].copy_from_slice(&f64::INFINITY.to_le_bytes())
            },
            sealed,
        )));
        // unknown status bit
        assert_invalid_data(read(damaged(
            &|b| {
                let last = b.len() - 1;
                b[last] = 0x80
            },
            sealed,
        )));
        // header size
        assert_invalid_data(read(damaged(
            &|b| b[12..16].copy_from_slice(&72u32.to_le_bytes()),
            sealed,
        )));
    }

    // a single flipped bit anywhere in the data is caught by the checksum
    for position in [64 + 48 * 500 + 3, 64 + 48 * 1050 + 17, 24, 28] {
        let message = assert_invalid_data(read(damaged(&|b| b[position] ^= 0x10, false)));
        assert!(message.contains("checksum"), "{message}");
    }

    // trailing bytes, truncation
    let mut longer = good.clone();
    longer.extend_from_slice(&[0u8; 100]);
    assert_invalid_data(trajectory_file::from_bytes(&longer));
    assert_invalid_data(trajectory_file::from_bytes(&good[..good.len() - 1]));
    assert_invalid_data(trajectory_file::from_bytes(&good[..63]));
}

#[test]
fn defect10_version_one_files_are_still_read_with_the_structural_checks() {
    let t = sample(40);
    let mut v1 = trajectory_file::to_bytes(&t).unwrap();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    v1[40..44].fill(0); // version 1 had no checksum: bytes 40..63 zero
    let back = trajectory_file::from_bytes(&v1).unwrap();
    assert_eq!(t.path_pan(), back.path_pan());
    assert_eq!(t.correction_roll(), back.correction_roll());
    assert_eq!(t.status(), back.status());
    let mut longer = v1.clone();
    longer.push(0);
    assert_invalid_data(trajectory_file::from_bytes(&longer));
    let mut shortened = v1.clone();
    shortened[16..24].copy_from_slice(&39i64.to_le_bytes());
    assert_invalid_data(trajectory_file::from_bytes(&shortened));
    let mut reserved = v1.clone();
    reserved[41] = 7;
    assert_invalid_data(trajectory_file::from_bytes(&reserved));
}

// =====================================================================================
// Defect 11: ReadCsv dropped unparseable lines; strength and status were lost
// =====================================================================================

#[test]
fn defect11_csv_is_strict_and_own_dumps_round_trip_completely() {
    let t = sample(20);
    let dump = trajectory_file::csv_text(&t);
    assert!(dump.starts_with("# OV180STB-CSV 1 fps=60000/1001 strength=2"));
    let rate = (Some(60000), Some(1001));

    let back = trajectory_file::read_csv_str(&dump, None, None).unwrap();
    assert_eq!(t.path_pan(), back.path_pan());
    assert_eq!(t.correction_tilt(), back.correction_tilt());
    assert_eq!(CorrectionStrength::Standard, back.strength());
    assert_eq!(t.status(), back.status());
    assert_eq!(60000, back.fps_numerator());
    assert_eq!(1001, back.fps_denominator());
    assert_eq!(
        20,
        trajectory_file::read_csv_str(&dump, rate.0, rate.1)
            .unwrap()
            .frame_count()
    );
    let message = assert_invalid_data(trajectory_file::read_csv_str(
        &dump,
        Some(30000),
        Some(1001),
    ));
    assert!(message.contains("30000/1001"), "{message}");

    // the review's file: five lines, one of them garbage, one with a letter in a number column
    let six = "0.5, -0.25, 0.125, 10, 20, 30\ngarbage line\n1.5, -1.25, 1.125, 11, 21, 31\n2.5, -1.25, x, 12, 22, 32\n3.5, -1.25, 1.125, 13, 23, 33\n";
    let message = assert_invalid_data(trajectory_file::read_csv_str(six, rate.0, rate.1));
    assert!(message.contains("Line 2"), "{message}");
    let letter = six.replace("garbage line\n", "");
    let message = assert_invalid_data(trajectory_file::read_csv_str(&letter, rate.0, rate.1));
    assert!(message.contains("Line 3"), "{message}");
    assert!(message.contains("column 3"), "{message}");

    // a clean six-column file (the reference's temporary CSV layout) reads; blank lines are allowed
    let plain = trajectory_file::read_csv_str(
        "0.5, -0.25, 0.125, 10, 20, 30\n\n1.5, -1.25, 1.125, 11, 21, 31\n",
        rate.0,
        rate.1,
    )
    .unwrap();
    assert_eq!(2, plain.frame_count());
    assert_eq!([30.0, 31.0], plain.path_roll());
    assert!(plain.status().is_none());
    assert_eq!(CorrectionStrength::None, plain.strength());
    // ... but it carries no frame rate
    assert_invalid_data(trajectory_file::read_csv_str(
        "0.5, -0.25, 0.125, 10, 20, 30\n",
        None,
        None,
    ));

    // seven columns are ambiguous; mixed layouts, a wrong frame index, NaN and a bad status are refused
    for text in [
        "0, 0.5, -0.25, 0.125, 10, 20, 30\n",
        "0.5,0,0,1,2,3\n1,0.5,0,0,1,2,3,0\n",
        "0,0.5,0,0,1,2,3,0\n2,0.5,0,0,1,2,3,0\n",
        "0.5,0,0,NaN,2,3\n",
        "0,0.5,0,0,1,2,3,64\n",
    ] {
        assert_invalid_data(trajectory_file::read_csv_str(text, rate.0, rate.1));
    }

    assert_invalid_data(trajectory_file::read_csv_str(
        &format!("{dump}# late comment\n"),
        None,
        None,
    ));
    assert_argument(trajectory_file::read_csv_str(&dump, Some(60000), None));

    // an own dump of an earlier build (column header, no "#" line) still reads, strength unknown
    let old = &dump[dump.find('\n').unwrap() + 1..];
    let from_old = trajectory_file::read_csv_str(old, rate.0, rate.1).unwrap();
    assert_eq!(t.status(), from_old.status());
    assert_eq!(CorrectionStrength::None, from_old.strength());
}

// =====================================================================================
// Defect 12: provider exceptions surfaced as AggregateException
// =====================================================================================

/// Stand-ins for the exception classes the C# provider throws.
#[derive(Debug)]
struct TestIoError(String);
#[derive(Debug)]
struct TestOperationCanceled(String);
#[derive(Debug)]
struct TestTaskCanceled;

macro_rules! test_error {
    ($name:ty, $text:expr) => {
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                #[allow(clippy::redundant_closure_call)]
                f.write_str(&($text)(self))
            }
        }

        impl std::error::Error for $name {}
    };
}

test_error!(TestIoError, |e: &TestIoError| e.0.clone());
test_error!(TestOperationCanceled, |e: &TestOperationCanceled| e
    .0
    .clone());
test_error!(TestTaskCanceled, |_: &TestTaskCanceled| {
    "A task was canceled.".to_string()
});

#[track_caller]
fn provider_error(result: Result<AnalysisResult, StabilizerError>) -> ProviderError {
    match result {
        Err(StabilizerError::Provider(error)) => error,
        Err(other) => panic!("expected the provider's error, got {other:?}"),
        Ok(_) => panic!("expected the provider's error, got a result"),
    }
}

#[test]
fn defect12_provider_exceptions_are_passed_on_unwrapped() {
    let clip = SyntheticClip::new(Some(small(60)));
    let failing_at_37 = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        if f == 37 {
            Err(Box::new(TestIoError("disk gone at frame 37".to_string())))
        } else {
            clip.provide(f, h)
        }
    };
    let error = provider_error(try_analyze(&clip, options(8), Some(&failing_at_37)));
    let io = error
        .downcast_ref::<TestIoError>()
        .expect("the provider's own error type");
    assert_eq!("disk gone at frame 37", io.0);
    assert_eq!("disk gone at frame 37", error.to_string());

    // an OperationCanceledException of the provider's own (not the token passed in)
    let cancelled_at_5 = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        if f == 5 {
            Err(Box::new(TestOperationCanceled(
                "decoder was shut down".to_string(),
            )))
        } else {
            clip.provide(f, h)
        }
    };
    let error = provider_error(try_analyze(&clip, options(8), Some(&cancelled_at_5)));
    assert!(error.downcast_ref::<TestOperationCanceled>().is_some());
    let task_cancelled_at_5 = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        if f == 5 {
            Err(Box::new(TestTaskCanceled))
        } else {
            clip.provide(f, h)
        }
    };
    let error = provider_error(try_analyze(&clip, options(1), Some(&task_cancelled_at_5)));
    assert!(error.downcast_ref::<TestTaskCanceled>().is_some());

    // the token itself, cancelled from inside the provider
    let source = CancellationToken::new();
    let request = clip.create_request(Some(options(8)));
    assert_canceled(stabilization_analyzer::analyze(
        &request,
        &|f, h| {
            if f == 9 {
                source.cancel();
            }

            clip.provide(f, h)
        },
        None,
        Some(&source),
    ));

    // already cancelled: no frame is asked for
    let calls = AtomicI32::new(0);
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    assert_canceled(stabilization_analyzer::analyze(
        &request,
        &|f, h| {
            calls.fetch_add(1, Ordering::SeqCst);
            clip.provide(f, h)
        },
        None,
        Some(&cancelled),
    ));
    assert_eq!(0, calls.load(Ordering::SeqCst));
}

// =====================================================================================
// Defect 13: small undeclared departures from the notes
// =====================================================================================

#[test]
fn defect13_1_negative_step_count_means_steps_per_degree_of_the_clamped_range() {
    // note 05 4.4a: "a negative stage step count -n means: steps = round(n * range)"
    let options = AnalysisOptions {
        stages: vec![
            SearchStage::grid(4.0, 4.0, 3.0, -4, -2, -3),
            SearchStage::new(1.0, 1.0, 0.7, 1, 1, 1, 7, 100, 0.0, 0.0),
        ],
        long_stages: vec![SearchStage::new(1.0, 1.0, 1.0, -3, 1, 1, 1, 100, 0.0, 0.0)],
        ..AnalysisOptions::default()
    };
    let at60 = adapted_60(&options);
    assert_eq!(8, at60.stages[0].pan_steps); // round(4 * 1.998)
    assert_eq!(4, at60.stages[0].tilt_steps); // round(2 * 1.998)
    assert_eq!(4, at60.stages[0].roll_steps); // round(3 * 1.4985) = round(4.4955)
    assert_eq!(1, at60.stages[1].pan_steps);
    assert_eq!(3, at60.long_stages[0].pan_steps); // round(3 * 1.0)
    let at30 = AdaptedParameters::compute(&options, 30000.0 / 1001.0).unwrap();
    assert_eq!(16, at30.stages[0].pan_steps); // round(4 * 3.996)
    assert_eq!(9, at30.stages[0].roll_steps); // round(3 * 2.997)

    // and the solver searches with them: 1.3 degrees of pan is found by the grid stage alone
    let pairs = pairs_of(motion_model::previous_to_current(1.25, 0.0, 0.0, None));
    let grid_only = AnalysisOptions {
        stages: vec![SearchStage::grid(4.0, 0.0, 0.0, -4, 0, 0)],
        ..AnalysisOptions::default()
    };
    let result = RotationSolver::new(&grid_only).solve_default(
        &pairs,
        &adapted_60(&grid_only).stages,
        0.0,
        0.0,
        0.0,
    );
    assert_equal_precision(1.24875, result.pan, 9); // 5 steps of 1.998 / 8
}

#[test]
fn defect13_2_an_undelivered_reference_frame_is_replaced_by_the_nearest_buffered_one() {
    let clip = SyntheticClip::new(Some(small(45)));
    let without_10 = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        if f == 10 {
            Ok(None)
        } else {
            clip.provide(f, h)
        }
    };
    let result = analyze(&clip, options(8), Some(&without_10));
    let status = status_of(&result);
    // anchor 10: its own frame is missing -> no match possible
    assert!(has(status[10], FrameStatus::DRIFT_FAILED));
    assert_eq!(-1, result.drift_reference_frames[10]);
    // anchor 20: frame g = 10 is not in the buffer -> frame 11 is taken (note 05 4.5a step 1)
    assert_eq!(11, result.drift_reference_frames[20]);
    assert!(!has(status[20], FrameStatus::DRIFT_FAILED));
    assert_eq!(20, result.drift_reference_frames[30]);
    let (pan, tilt, roll) = motion_model::from_camera_increment(
        &(clip.camera_to_world[11].transpose() * clip.camera_to_world[20]),
        None,
    );
    let path = &result.path;
    near(pan, path.path_pan()[20] - path.path_pan()[11], 0.01);
    near(tilt, path.path_tilt()[20] - path.path_tilt()[11], 0.01);
    near(roll, path.path_roll()[20] - path.path_roll()[11], 0.01);
    // elsewhere nothing changes
    assert_eq!(-1, result.drift_reference_frames[21]);
    assert_eq!(30, result.drift_reference_frames[40]);
}

#[test]
fn defect13_2_a_black_reference_frame_follows_the_chosen_rule() {
    let clip = SyntheticClip::new(Some(small(45)));
    let black_at_20 = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        let mut frame = provided(&clip, f, h)?;
        if f == 20 {
            Arc::make_mut(&mut frame.left).pixels.fill(0.0);
            Arc::make_mut(&mut frame.right).pixels.fill(0.0);
        }

        Ok(Some(frame))
    };

    // literal reading (default): the black frame was delivered, so it is "in the buffer"; both long matches fail
    let literal = analyze(&clip, options(8), Some(&black_at_20));
    assert!(has(status_of(&literal)[20], FrameStatus::DRIFT_FAILED));
    assert!(has(status_of(&literal)[30], FrameStatus::DRIFT_FAILED));
    assert_eq!(20, literal.drift_reference_frames[30]);

    // the other reading: a frame without keypoints is not buffered; anchor 30 is matched against frame 21
    let usable = analyze(
        &clip,
        AnalysisOptions {
            drift_reference: DriftReferenceRule::UsableFrames,
            ..options(8)
        },
        Some(&black_at_20),
    );
    assert!(has(status_of(&usable)[20], FrameStatus::DRIFT_FAILED));
    assert!(!has(status_of(&usable)[30], FrameStatus::DRIFT_FAILED));
    assert_eq!(21, usable.drift_reference_frames[30]);
}

#[test]
fn defect13_3_progress_is_reported_once_per_frame_in_order() {
    let clip = SyntheticClip::new(Some(small(45)));
    let request = clip.create_request(Some(options(2)));
    let mut seen: Vec<AnalysisProgress> = Vec::new();
    let thread = std::thread::current().id();
    let mut same_thread = true;
    let mut record = |p: AnalysisProgress| {
        seen.push(p);
        same_thread &= std::thread::current().id() == thread;
    };
    stabilization_analyzer::analyze(
        &request,
        &|f, h| clip.provide(f, h),
        Some(&mut record),
        None,
    )
    .unwrap();
    assert!(same_thread);
    assert_eq!(45, seen.len());
    for (i, progress) in seen.iter().enumerate() {
        let i = i as i32;
        assert_eq!(i + 1, progress.frames_done);
        assert_eq!(45, progress.frame_count);
        assert_eq!((i + 1) * 100 / 45, progress.percent()); // note 05 4.1 step 5
    }

    // cancelling from the callback stops before the next call
    let source = CancellationToken::new();
    let mut calls = 0;
    let mut cancel_at_3 = |_: AnalysisProgress| {
        calls += 1;
        if calls == 3 {
            source.cancel();
        }
    };
    assert_canceled(stabilization_analyzer::analyze(
        &request,
        &|f, h| clip.provide(f, h),
        Some(&mut cancel_at_3),
        Some(&source),
    ));
    assert_eq!(3, calls);
}

// =====================================================================================
// Defect 14: unvalidated request values
// =====================================================================================

#[test]
fn defect14_unusable_request_values_are_refused() {
    let clip = SyntheticClip::new(Some(small(6)));
    let good = clip.create_request(Some(options(8)));
    let calls = AtomicI32::new(0);
    let provider = |f: i32, h: i32| -> Result<Option<StereoLumaFrame>, ProviderError> {
        calls.fetch_add(1, Ordering::SeqCst);
        clip.provide(f, h)
    };
    let run =
        |request: AnalysisRequest| stabilization_analyzer::analyze(&request, &provider, None, None);
    let with_options = |options: AnalysisOptions| AnalysisRequest {
        options,
        ..good.clone()
    };

    assert_out_of_range(run(AnalysisRequest {
        source_height: 0,
        ..good.clone()
    }));
    assert_out_of_range(run(AnalysisRequest {
        source_height: -4320,
        ..good.clone()
    }));
    assert_argument(run(with_options(AnalysisOptions {
        stages: Vec::new(),
        ..options(8)
    })));
    assert_argument(run(with_options(AnalysisOptions {
        long_stages: Vec::new(),
        ..options(8)
    })));
    // C#: `Stages = null!` -> ArgumentNullException; a stage list cannot be null here.
    assert_out_of_range(run(with_options(AnalysisOptions {
        max_features: 0,
        ..options(8)
    })));
    assert_out_of_range(run(with_options(AnalysisOptions {
        min_matches: 0,
        ..options(8)
    })));
    assert_out_of_range(run(with_options(AnalysisOptions {
        base_height: 0,
        ..options(8)
    })));
    assert_out_of_range(run(with_options(AnalysisOptions {
        max_residual_to_radius_ratio: 0.0,
        ..options(8)
    })));
    assert_out_of_range(run(with_options(AnalysisOptions {
        max_invalid_pixel_fraction: 2.0,
        ..options(8)
    })));
    assert_out_of_range(run(with_options(AnalysisOptions {
        max_det_pan: f64::NAN,
        ..options(8)
    })));
    assert_out_of_range(run(AnalysisRequest {
        frame_count: 0,
        ..good.clone()
    }));
    assert_out_of_range(run(AnalysisRequest {
        fps_numerator: 0,
        ..good.clone()
    }));
    assert_argument(run(with_options(AnalysisOptions {
        patch_size: 24,
        ..options(8)
    })));
    assert_eq!(0, calls.load(Ordering::SeqCst)); // nothing was decoded for an unusable request

    // LongStages may be empty when the drift step is off; MaxThreads is clamped, not refused
    let result = run(with_options(AnalysisOptions {
        long_stages: Vec::new(),
        drift_offset_span: 0,
        ..options(-5)
    }))
    .unwrap();
    assert_eq!(1, result.threads);
    assert_eq!(6, calls.load(Ordering::SeqCst));
}
