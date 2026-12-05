//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/FixTests.cs.
//!
//! One regression test (or more) per defect of the second independent test of the noise handling:
//! 1 a moving object decides the motion, 2 the frames after the last drift anchor, 4 a black or undecodable
//! lead-in, 5 a clip that gets dark, 6 the reported scatter, 7 a dark scene of soft texture, 8 Fixed against
//! Automatic. (Defect 3 was a statement in the README.)

use std::f64::consts::PI;
use std::sync::atomic::{AtomicI32, Ordering};

use super::dotnet_random::DotNetRandom;
use super::support::assert_equal_precision;
use crate::dotnet::{cmath, max_f64, min_f64};
use crate::keypoints::EyeKeypoints;
use crate::matching::RayPairs;
use crate::rotation_solver::{MixedRange, RotationSolver, SolveLimits, SolveResult};
use crate::stabilization_analyzer;
use crate::synthetic::{SyntheticClip, SyntheticOptions};
use crate::{
    motion_model, AdaptedParameters, AnalysisOptions, AnalysisRequest, AnalysisResult,
    FrameProvider, FrameStatus, LumaImage, Mat3, NoiseConditioning, SearchStage, StereoLumaFrame,
};

const DEG: f64 = PI / 180.0;

fn options(threads: i32) -> AnalysisOptions {
    AnalysisOptions {
        max_threads: threads,
        enforce_minimum_length: false,
        ..AnalysisOptions::default()
    }
}

fn dark_full(frames: i32) -> SyntheticOptions {
    SyntheticOptions {
        frame_count: frames,
        exposure: 0.0005,
        read_noise: 0.00021,
        shot_noise: 0.0031,
        sensor_black: true,
        ..SyntheticOptions::default()
    }
}

fn analyze(
    clip: &SyntheticClip,
    options: AnalysisOptions,
    provider: Option<&FrameProvider<'_>>,
) -> AnalysisResult {
    let own = |f: i32, h: i32| clip.provide(f, h);
    stabilization_analyzer::analyze(
        &clip.create_request(Some(options)),
        provider.unwrap_or(&own),
        None,
        None,
    )
    .expect("the analysis succeeds")
}

fn has(status: FrameStatus, flag: FrameStatus) -> bool {
    (status & flag).0 != 0
}

fn status_of(result: &AnalysisResult) -> &[FrameStatus] {
    result.path.status().expect("an analysed path has a status")
}

fn failed(result: &AnalysisResult) -> usize {
    status_of(result)
        .iter()
        .skip(1)
        .filter(|s| has(**s, FrameStatus::FAILED))
        .count()
}

fn worst(result: &AnalysisResult, clip: &SyntheticClip, from: usize, to: usize) -> f64 {
    let mut worst = 0.0;
    for f in from..to {
        worst = max_f64(
            worst,
            max_f64(
                (result.chained_motion_pan[f] - clip.true_motion_pan[f]).abs(),
                max_f64(
                    (result.chained_motion_tilt[f] - clip.true_motion_tilt[f]).abs(),
                    (result.chained_motion_roll[f] - clip.true_motion_roll[f]).abs(),
                ),
            ),
        );
    }

    worst
}

/// The C# call `solver.Solve(pairs, stages, 0, 0, 0, residualLimit, pixel, scatterLimit, errorLimit, range)`.
fn solve(
    solver: &RotationSolver,
    pairs: &RayPairs,
    stages: &[SearchStage],
    residual_limit: f64,
    pixel: f64,
    scatter_limit: f64,
    error_limit: f64,
    range: Option<MixedRange>,
) -> SolveResult {
    let limits = SolveLimits {
        residual_limit_degrees: residual_limit,
        pixel_angle_radians: pixel,
        scatter_limit_base_degrees: scatter_limit,
        error_limit_degrees: error_limit,
        mixed_range: range,
    };
    solver.solve(pairs, stages, 0.0, 0.0, 0.0, &limits)
}

fn gauss(random: &mut DotNetRandom) -> f64 {
    let radius = (-2.0 * cmath::ln(1.0 - random.next_double())).sqrt();
    radius * cmath::cos(2.0 * PI * random.next_double())
}

// =====================================================================================
// Defect 1: the motion of a part of the picture that moves on its own
// =====================================================================================

/// Matches of a background (everywhere in the field of view) and of an object (inside a cone of the given half
/// angle around a direction 20 degrees off the axis), each following its own rotation, with position noise.
fn two_motions(
    background: &Mat3,
    background_count: usize,
    moving: &Mat3,
    moving_count: usize,
    cone_degrees: f64,
    scatter_degrees: f64,
    seed: i32,
) -> RayPairs {
    let mut random = DotNetRandom::new(seed);
    let mut pairs = RayPairs::new();
    let count = background_count + moving_count;
    let mut a = EyeKeypoints::new(count);
    let mut b = EyeKeypoints::new(count);
    for i in 0..count {
        let is_object = i >= background_count;
        let (x, y, z);
        if is_object {
            // inside the cone around the direction 20 degrees to the side of the axis (0, 0, -1)
            let theta = cone_degrees * DEG * random.next_double().sqrt();
            let phi = random.next_double() * 2.0 * PI;
            let (lx, ly, lz) = (
                cmath::sin(theta) * cmath::cos(phi),
                cmath::sin(theta) * cmath::sin(phi),
                -cmath::cos(theta),
            );
            let (c, s) = (cmath::cos(20.0 * DEG), cmath::sin(20.0 * DEG));
            (x, y, z) = (c * lx - s * lz, ly, s * lx + c * lz);
        } else {
            let theta = cmath::acos(1.0 - 0.8 * random.next_double());
            let phi = random.next_double() * 2.0 * PI;
            (x, y, z) = (
                cmath::sin(theta) * cmath::cos(phi),
                cmath::sin(theta) * cmath::sin(phi),
                -cmath::cos(theta),
            );
        }

        let (mut bx, mut by, bz) = (if is_object { moving } else { background }).apply(x, y, z);
        bx += gauss(&mut random) * scatter_degrees * DEG;
        by += gauss(&mut random) * scatter_degrees * DEG;
        let length = (bx * bx + by * by + bz * bz).sqrt();
        (a.rx[i], a.ry[i], a.rz[i]) = (x as f32, y as f32, z as f32);
        (b.rx[i], b.ry[i], b.rz[i]) = (
            (bx / length) as f32,
            (by / length) as f32,
            (bz / length) as f32,
        );
        pairs.add(&a, i, &b, i);
    }

    pairs
}

#[test]
fn defect1_an_object_with_more_keypoints_than_the_background_does_not_decide_the_motion() {
    // (0.5, 0.02): a drift anchor: the object has moved far against the scatter
    // (0.25, 0.05): one frame of a fast object in a noisy picture (the "level 40" case of the test report)
    for (object_pan, scatter) in [(0.5, 0.02), (0.25, 0.05)] {
        let options = options(8);
        let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
        let solver = RotationSolver::new(&options);
        const PIXEL: f64 = 0.097 * DEG;
        let pixel_limit = options.max_scatter_pixels * 0.097;

        // 400 background matches turn by (0.05, -0.03, 0.02); 600 matches on an object that covers a 25 degree cone
        // (a tenth of the picture) move by another objectPan degrees of pan.
        let background = motion_model::previous_to_current(0.05, -0.03, 0.02, None);
        let moving = motion_model::previous_to_current(0.05 + object_pan, -0.03, 0.02, None);
        let pairs = two_motions(&background, 400, &moving, 600, 25.0, scatter, 5);

        // The median of all matches (the solve as it was, and as it still is without the mixed-motion test) follows the object.
        let median = solve(
            &solver,
            &pairs,
            &adapted.stages,
            1.65,
            PIXEL,
            pixel_limit,
            options.max_motion_error_degrees,
            None,
        );
        println!(
            "median solve: pan {:.4} (background 0.05, object {}), ok {}, residual {:.4}, scatter {:.4}",
            median.pan,
            0.05 + object_pan,
            median.ok,
            median.median_residual_degrees,
            median.raw_scatter_degrees
        );
        assert!(median.ok);
        assert!(
            median.pan > 0.05 + 0.4 * object_pan,
            "without the test the object pulls the motion: pan {}",
            median.pan
        );
        assert!(!median.mixed);

        // With it: the rotation that most of the picture area agrees with.
        let range = MixedRange {
            pan: 2.998,
            tilt: 2.998,
            roll: 2.1985,
        };
        let area = solve(
            &solver,
            &pairs,
            &adapted.stages,
            1.65,
            PIXEL,
            pixel_limit,
            options.max_motion_error_degrees,
            Some(range),
        );
        println!(
            "area solve: pan {:.4} tilt {:.4} roll {:.4}, mixed {}, resolved {}, agreement {:.2}, ok {}",
            area.pan, area.tilt, area.roll, area.mixed, area.resolved, area.agreement, area.ok
        );
        assert!(area.ok);
        assert!(area.mixed && area.resolved);
        assert!(
            area.pan >= 0.05 - 0.02 && area.pan <= 0.05 + 0.02,
            "pan {}",
            area.pan
        );
        assert!(
            area.tilt >= -0.03 - 0.02 && area.tilt <= -0.03 + 0.02,
            "tilt {}",
            area.tilt
        );
        assert!(
            area.roll >= 0.02 - 0.02 && area.roll <= 0.02 + 0.02,
            "roll {}",
            area.roll
        );
        assert!(
            area.agreement > 0.6,
            "most of the picture agrees: {}",
            area.agreement
        );

        // Switched off by option: the old result, bit for bit.
        let off_solver = RotationSolver::new(&AnalysisOptions {
            mixed_motion_ratio: f64::INFINITY,
            ..options.clone()
        });
        let off = solve(
            &off_solver,
            &pairs,
            &adapted.stages,
            1.65,
            PIXEL,
            pixel_limit,
            options.max_motion_error_degrees,
            Some(range),
        );
        assert_eq!(median.pan, off.pan);
        assert_eq!(median.tilt, off.tilt);
    }
}

#[test]
fn defect1_matches_that_fit_one_rotation_are_left_alone_and_a_picture_split_in_two_is_flagged() {
    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let solver = RotationSolver::new(&options);
    const PIXEL: f64 = 0.097 * DEG;
    let pixel_limit = options.max_scatter_pixels * 0.097;
    let range = MixedRange {
        pan: 2.998,
        tilt: 2.998,
        roll: 2.1985,
    };

    // One rotation, position noise only: residual and scatter agree, the test does not trip, nothing changes.
    let rotation = motion_model::previous_to_current(0.3, -0.2, 0.1, None);
    let single = two_motions(&rotation, 800, &rotation, 0, 25.0, 0.04, 7);
    let without = solve(
        &solver,
        &single,
        &adapted.stages,
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
        None,
    );
    let with = solve(
        &solver,
        &single,
        &adapted.stages,
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
        Some(range),
    );
    println!(
        "one rotation: residual {:.4}, scatter {:.4}, mixed {}",
        with.median_residual_degrees, with.raw_scatter_degrees, with.mixed
    );
    assert!(!with.mixed);
    assert!(with.agreement.is_nan());
    assert_eq!(without.pan, with.pan);
    assert_eq!(without.tilt, with.tilt);
    assert_eq!(without.roll, with.roll);

    // A motion beyond the search range: residual far above the scatter, the test trips, but the rotation that the
    // picture agrees with lies outside the range and is not taken; the solve stays saturated as before.
    let far = motion_model::previous_to_current(3.5, 0.0, 0.0, None);
    let beyond = two_motions(&far, 800, &far, 0, 25.0, 0.02, 8);
    let saturated = solve(
        &solver,
        &beyond,
        &adapted.stages,
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
        Some(range),
    );
    println!(
        "3.5 deg/frame: pan {:.3}, mixed {}, resolved {}, at limit {}",
        saturated.pan, saturated.mixed, saturated.resolved, saturated.at_limit
    );
    assert!(saturated.ok && saturated.at_limit && saturated.mixed && !saturated.resolved);
    assert_equal_precision(2.998, saturated.pan, 3);
}

#[test]
fn defect1_a_near_scene_is_not_taken_for_a_moving_object() {
    // The scene 0.5 m away: when the camera turns, each lens (30 mm off the centre) moves, and the near scene
    // shifts in the picture, in opposite directions in the two eyes. The residual is then far above the
    // scatter and the mixed-motion test trips, but no rotation is agreed with by both eyes in a larger part
    // of the picture than the median solve: the result must stay what it is without the test.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        frame_count: 41,
        sphere_radius_metres: 0.5,
        pan_rate_degrees_per_frame: 0.8,
        ..SyntheticOptions::default()
    }));
    let with = analyze(&clip, options(8), None);
    let without = analyze(
        &clip,
        AnalysisOptions {
            mixed_motion_ratio: f64::INFINITY,
            ..options(8)
        },
        None,
    );
    let (ideal_pan, ideal_tilt, ideal_roll) = clip.ideal_path(with.adapted.drift_span, true);
    let error = |r: &AnalysisResult| -> f64 {
        (0..41).fold(f64::NEG_INFINITY, |m, f| {
            let e = max_f64(
                (r.path.path_pan()[f] - ideal_pan[f]).abs(),
                max_f64(
                    (r.path.path_tilt()[f] - ideal_tilt[f]).abs(),
                    (r.path.path_roll()[f] - ideal_roll[f]).abs(),
                ),
            );
            if e > m {
                e
            } else {
                m
            }
        })
    };
    let tripped = with.motion_agreement.iter().filter(|a| !a.is_nan()).count()
        + with
            .drift_motion_agreement
            .iter()
            .filter(|a| !a.is_nan())
            .count();
    println!(
        "scene at 0.5 m: path error against the ideal path {:.5} deg with the test ({tripped} solves tripped it), {:.5} deg without",
        error(&with),
        error(&without)
    );
    assert_eq!(0, failed(&with));
    assert!(
        tripped > 0,
        "the scene must trip the test for this to mean anything"
    );
    assert!(error(&with) < 0.06, "path error {}", error(&with));
    assert!(
        error(&with) <= error(&without) + 0.005,
        "{} against {} without the test",
        error(&with),
        error(&without)
    );
}

// =====================================================================================
// Defect 2: the frames after the last drift anchor
// =====================================================================================

#[test]
fn defect2_the_last_frame_of_the_clip_is_anchored_too() {
    // 36 frames at 59.94 fps: span 10, regular anchors at 10, 20, 30; frames 31..35 used to keep the plain sum.
    // Strong noise makes the one-frame sum wander, which is what the anchors are for.
    let small = |frames: i32| SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: frames,
        ..SyntheticOptions::default()
    };
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        read_noise: 0.02,
        shot_noise: 0.06,
        ..small(36)
    }));
    let with = analyze(&clip, options(8), None);
    let without = analyze(
        &clip,
        AnalysisOptions {
            anchor_clip_end: false,
            ..options(8)
        },
        None,
    );
    let status = status_of(&with);

    assert!(has(status[35], FrameStatus::DRIFT_ANCHOR));
    assert!(!has(status[35], FrameStatus::DRIFT_FAILED));
    assert_eq!(25, with.drift_reference_frames[35]);
    assert!(with.drift_match_counts[35] > 100);
    assert!(!has(status_of(&without)[35], FrameStatus::DRIFT_ANCHOR));
    assert_eq!(-1, without.drift_reference_frames[35]);
    assert_eq!(
        4,
        status
            .iter()
            .filter(|s| has(**s, FrameStatus::DRIFT_ANCHOR))
            .count()
    );

    // Up to the last regular anchor nothing changes; after it the correction grows linearly to the last frame.
    for f in 0..=30 {
        assert_eq!(without.path.path_pan()[f], with.path.path_pan()[f]);
        assert_eq!(without.path.path_tilt()[f], with.path.path_tilt()[f]);
        assert_eq!(without.path.path_roll()[f], with.path.path_roll()[f]);
    }

    let step = (with.path.path_pan()[35] - without.path.path_pan()[35]) / 5.0;
    assert_ne!(0.0, step);
    for i in 1..=5usize {
        assert_equal_precision(
            without.path.path_pan()[30 + i] + i as f64 * step,
            with.path.path_pan()[30 + i],
            12,
        );
    }

    // The anchored end is the direct measurement over frames 25..35 on top of the anchored path at frame 25.
    // Against the path the method gives from perfect measurements (the same procedure fed with the true
    // rotations) the last frame is then as good as the regular anchors are.
    let (ideal_pan, ideal_tilt, ideal_roll) = clip.ideal_path(with.adapted.drift_span, true);
    let (plain_pan, plain_tilt, plain_roll) = clip.ideal_path(with.adapted.drift_span, false);
    // (C#: Math.Pow(x, 2); the values are only compared with a tolerance.)
    let error = |r: &AnalysisResult, p: &[f64], t: &[f64], l: &[f64], f: usize| -> f64 {
        ((r.path.path_pan()[f] - p[f]).powi(2)
            + (r.path.path_tilt()[f] - t[f]).powi(2)
            + (r.path.path_roll()[f] - l[f]).powi(2))
        .sqrt()
    };
    let at_end = error(&with, &ideal_pan, &ideal_tilt, &ideal_roll, 35);
    let at_anchor = error(&with, &ideal_pan, &ideal_tilt, &ideal_roll, 30);
    println!(
        "path error with the end anchor: last frame {at_end:.5} deg, last regular anchor {at_anchor:.5} deg; without it (against its own ideal path): last frame {:.5} deg",
        error(&without, &plain_pan, &plain_tilt, &plain_roll, 35)
    );
    assert!(at_end < 0.01, "error at the anchored last frame {at_end}");
    for f in 0..=30 {
        assert_eq!(plain_pan[f], ideal_pan[f]);
    }

    // A clip that ends on a regular anchor, and one shorter than a span, get no extra anchor.
    let even = SyntheticClip::new(Some(small(31)));
    assert_eq!(
        3,
        status_of(&analyze(&even, options(8), None))
            .iter()
            .filter(|s| has(**s, FrameStatus::DRIFT_ANCHOR))
            .count()
    );
    let tiny = SyntheticClip::new(Some(small(8)));
    assert!(!status_of(&analyze(&tiny, options(8), None))
        .iter()
        .any(|s| has(*s, FrameStatus::DRIFT_ANCHOR)));
}

// =====================================================================================
// Defects 4 and 5: the conditioning is decided along the clip, not once at its start
// =====================================================================================

#[test]
fn defect4_an_undecodable_lead_in_does_not_switch_the_conditioning_off() {
    let clip = SyntheticClip::new(Some(dark_full(12)));
    let result = analyze(
        &clip,
        options(8),
        Some(&|f, h| if f < 4 { Ok(None) } else { clip.provide(f, h) }),
    );
    println!(
        "frames 0..3 missing: failed {}, settings {}, blur {:.2}, noise pictures {:?}",
        failed(&result),
        result.conditioning_settings.len(),
        result.conditioning.blur_sigma,
        result.conditioning.noise.as_ref().map(|n| n.pictures)
    );
    assert!(result.conditioning.active());
    assert_eq!(4, failed(&result)); // frames 1..4: one frame of the pair is missing
    assert!(!status_of(&result)
        .iter()
        .skip(5)
        .any(|s| has(*s, FrameStatus::FAILED)));
    assert!(result.conditioning_index.iter().skip(5).all(|i| *i >= 0));
    assert!(
        worst(&result, &clip, 5, 12) < 0.05,
        "worst one-frame error {}",
        worst(&result, &clip, 5, 12)
    );
}

#[test]
fn defect4_a_black_lead_in_does_not_switch_the_conditioning_off() {
    // Frames 0..5 carry read noise only (lens cap, fade from black); the scene starts at frame 6.
    let clip = SyntheticClip::new(Some(dark_full(16)));
    let black = SyntheticClip::new(Some(SyntheticOptions {
        exposure: 1e-9,
        shot_noise: 0.0,
        ..dark_full(16)
    }));
    let result = analyze(
        &clip,
        options(8),
        Some(&|f, h| {
            if f < 6 {
                black.provide(f, h)
            } else {
                clip.provide(f, h)
            }
        }),
    );
    let status = status_of(&result);
    println!(
        "black lead-in: failed {} (frames {}), blur {:.2}",
        failed(&result),
        (1..16)
            .filter(|f| has(status[*f], FrameStatus::FAILED))
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(","),
        result.conditioning.blur_sigma
    );
    assert!(result.conditioning.active());
    assert!((1..=6).all(|f| has(status[f], FrameStatus::FAILED))); // nothing to match in black
    assert!(!status.iter().skip(7).any(|s| has(*s, FrameStatus::FAILED)));
    assert!(
        worst(&result, &clip, 7, 16) < 0.06,
        "worst one-frame error {}",
        worst(&result, &clip, 7, 16)
    );
}

#[test]
fn defect5_a_clip_that_starts_bright_and_gets_dark_is_conditioned_where_it_is_dark() {
    // Frames 0..19: the scene at full exposure (clean). Frames 20..: the same scene and camera path, dark.
    const N: usize = 50;
    const CUT: usize = 20;
    let dark = SyntheticClip::new(Some(dark_full(N as i32)));
    let bright = SyntheticClip::new(Some(SyntheticOptions {
        exposure: 1.0,
        ..dark_full(N as i32)
    }));
    let calls: Vec<AtomicI32> = (0..N).map(|_| AtomicI32::new(0)).collect();
    let provide = |f: i32, h: i32| {
        calls[f as usize].fetch_add(1, Ordering::SeqCst);
        if (f as usize) < CUT {
            bright.provide(f, h)
        } else {
            dark.provide(f, h)
        }
    };
    let index_text = |r: &AnalysisResult| {
        r.conditioning_index
            .iter()
            .map(|i| {
                if *i < 0 {
                    "-".to_string()
                } else {
                    i.to_string()
                }
            })
            .collect::<String>()
    };

    let result = analyze(&dark, options(8), Some(&provide));
    let status = status_of(&result);
    println!(
        "cut to dark at {CUT}: failed frames {}; conditioning index {}; settings {}",
        (1..N)
            .filter(|f| has(status[*f], FrameStatus::FAILED))
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(","),
        index_text(&result),
        result
            .conditioning_settings
            .iter()
            .map(|s| format!("blur {:.2}", s.blur_sigma))
            .collect::<Vec<_>>()
            .join(" / ")
    );
    assert!(calls.iter().all(|c| c.load(Ordering::SeqCst) == 1));
    assert!(result.conditioning_index.iter().take(CUT).all(|i| *i == -1)); // bright part: the plain picture, as before
    assert!(result
        .conditioning_index
        .iter()
        .skip(CUT + 1)
        .all(|i| *i >= 0)); // dark part: conditioned
    assert!(!status
        .iter()
        .skip(CUT + 1)
        .any(|s| has(*s, FrameStatus::FAILED)));
    assert!(!status
        .iter()
        .take(CUT)
        .any(|s| has(*s, FrameStatus::FAILED)));
    assert!(
        worst(&result, &dark, 1, CUT) < 0.01,
        "bright part: worst one-frame error {}",
        worst(&result, &dark, 1, CUT)
    );
    assert!(
        worst(&result, &dark, CUT + 1, N) < 0.06,
        "dark part: worst one-frame error {}",
        worst(&result, &dark, CUT + 1, N)
    );
    assert!(!status
        .iter()
        .skip(CUT + 11)
        .any(|s| has(*s, FrameStatus::DRIFT_FAILED)));

    // The decision does not depend on the thread count.
    let cut_to_dark = |f: i32, h: i32| {
        if (f as usize) < CUT {
            bright.provide(f, h)
        } else {
            dark.provide(f, h)
        }
    };
    let one = analyze(&dark, options(1), Some(&cut_to_dark));
    let three = analyze(&dark, options(3), Some(&cut_to_dark));
    assert_eq!(result.path.path_pan(), one.path.path_pan());
    assert_eq!(result.path.path_tilt(), three.path.path_tilt());
    assert_eq!(result.path.path_roll(), one.path.path_roll());
    assert_eq!(result.conditioning_index, three.conditioning_index);
    assert_eq!(result.path.status(), one.path.status());

    // The other way round (dark, then bright): the plain picture comes back, at the latest at the next probe.
    let reverse = analyze(
        &dark,
        AnalysisOptions {
            plain_probe_interval_frames: 16,
            ..options(8)
        },
        Some(&|f, h| {
            if (f as usize) < CUT {
                dark.provide(f, h)
            } else {
                bright.provide(f, h)
            }
        }),
    );
    println!(
        "cut to bright at {CUT}: conditioning index {}, failed {}",
        index_text(&reverse),
        failed(&reverse)
    );
    assert!(reverse
        .conditioning_index
        .iter()
        .skip(1)
        .take(CUT - 1)
        .all(|i| *i >= 0));
    assert_eq!(-1, reverse.conditioning_index[N - 1]);
    assert!(failed(&reverse) <= 1); // at most the pair across the cut
}

// =====================================================================================
// Defect 6: the reported scatter is the measured one
// =====================================================================================

#[test]
fn defect6_the_reported_scatter_is_not_capped_at_the_residual() {
    // The scene of the gate test: matches whose positions are set by noise.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: 30,
        texture_contrast: 0.02,
        read_noise: 0.01,
        ..SyntheticOptions::default()
    }));
    let gated = analyze(
        &clip,
        AnalysisOptions {
            conditioning: NoiseConditioning::Off,
            ..options(8)
        },
        None,
    );
    let (mut above, mut equal) = (0, 0);
    for f in 1..30 {
        let (residual, scatter, limit) = (
            gated.median_residual_degrees[f],
            gated.match_scatter_degrees[f],
            gated.scatter_limit_degrees[f],
        );
        above += i32::from(scatter > residual);
        equal += i32::from(scatter == residual);

        // the gate tests the smaller of the two, as documented
        assert_eq!(
            min_f64(scatter, residual) > limit,
            has(status_of(&gated)[f], FrameStatus::FAILED)
        );
    }

    println!("scatter above the residual in {above} of 29 frames, equal in {equal}");
    assert!(above >= 5, "for position noise the scatter lies on both sides of the residual; above in {above} frames");
    assert_eq!(0, equal); // equal to all digits was the sign of the cap

    // The solver keeps both values.
    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let rotation = motion_model::previous_to_current(0.3, -0.2, 0.1, None);
    let pairs = two_motions(&rotation, 300, &rotation, 0, 25.0, 0.5, 3);
    let solved = solve(
        &RotationSolver::new(&options),
        &pairs,
        &adapted.stages,
        1.65,
        0.097 * DEG,
        f64::INFINITY,
        f64::INFINITY,
        None,
    );
    assert_eq!(
        min_f64(solved.raw_scatter_degrees, solved.median_residual_degrees),
        solved.scatter_degrees
    );
}

// =====================================================================================
// Defect 7: a dark scene of soft texture
// =====================================================================================

/// A picture without corners: a sum of long waves around `level`, with read and shot noise (not clamped).
fn soft_picture(geometry: &LumaImage, level: f64, read: f64, gain: f64, seed: i32) -> LumaImage {
    let (w, h) = (geometry.width as usize, geometry.height as usize);
    let mut waves = DotNetRandom::new(99);
    const COUNT: usize = 24;
    let (mut kx, mut ky, mut phase, mut amplitude) =
        ([0f64; COUNT], [0f64; COUNT], [0f64; COUNT], [0f64; COUNT]);
    for i in 0..COUNT {
        let wavelength = 40.0 + 200.0 * waves.next_double();
        let angle = waves.next_double() * PI;
        (kx[i], ky[i]) = (
            2.0 * PI / wavelength * cmath::cos(angle),
            2.0 * PI / wavelength * cmath::sin(angle),
        );
        phase[i] = waves.next_double() * 2.0 * PI;
        amplitude[i] = 0.5 / (COUNT as f64).sqrt() * (0.5 + waves.next_double());
    }

    // Parallel.For over the rows; every row has its own generator, so the picture does not depend on the threads.
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
    let rows = crate::parallel::map(h, threads, |y| {
        let mut random = DotNetRandom::new(seed * 100003 + y as i32);
        let mut row = vec![0f32; w];
        for (x, pixel) in row.iter_mut().enumerate() {
            let mut v = 1.0f64;
            for i in 0..COUNT {
                v += amplitude[i] * cmath::cos(kx[i] * x as f64 + ky[i] * y as f64 + phase[i]);
            }

            let signal = level * max_f64(v, 0.05);
            let g = gauss(&mut random);
            *pixel = (signal + g * (gain * signal + read * read).sqrt()) as f32;
        }

        row
    });
    LumaImage::new(
        geometry.width,
        geometry.height,
        rows.concat(),
        geometry.origin_x,
        geometry.origin_y,
        geometry.scale,
    )
    .unwrap()
}

#[test]
fn defect7_a_dark_scene_of_soft_texture_is_tracked_with_a_stronger_blur() {
    // Static camera, level 40 with read noise 3.3 and shot gain 0.15 (the numbers of the target clip at four
    // times its light): every frame is the same soft picture under new noise. True motion: zero.
    const N: usize = 20;
    let shape = SyntheticClip::new(Some(SyntheticOptions {
        frame_count: N as i32,
        ..SyntheticOptions::default()
    }));
    let template = shape.provide(0, 2160).unwrap().unwrap();
    let frames: Vec<StereoLumaFrame> = (0..N as i32)
        .map(|f| {
            StereoLumaFrame::new(
                soft_picture(&template.left, 40.0, 3.3, 0.15, 2 * f + 1),
                soft_picture(&template.right, 40.0, 3.3, 0.15, 2 * f + 2),
            )
        })
        .collect();
    let request = |o: AnalysisOptions| -> AnalysisRequest { shape.create_request(Some(o)) };
    let provider = |f: i32, _h: i32| Ok(Some(frames[f as usize].clone()));

    let auto =
        stabilization_analyzer::analyze(&request(options(8)), &provider, None, None).unwrap();
    let used = &auto.conditioning_settings[auto.conditioning_index[N - 1] as usize];
    let worst = (1..N).fold(f64::NEG_INFINITY, |m, f| {
        let e = max_f64(
            auto.chained_motion_pan[f].abs(),
            max_f64(
                auto.chained_motion_tilt[f].abs(),
                auto.chained_motion_roll[f].abs(),
            ),
        );
        if e > m {
            e
        } else {
            m
        }
    });
    println!(
        "automatic: failed {}, settings {}, used blur {:.2}, matches {}..{}, worst one-frame motion {worst:.4} deg (truth 0)",
        failed(&auto),
        auto.conditioning_settings.iter().map(|s| format!("blur {:.2}", s.blur_sigma)).collect::<Vec<_>>().join(" / "),
        used.blur_sigma,
        auto.match_counts.iter().skip(1).min().unwrap(),
        auto.match_counts.iter().skip(1).max().unwrap()
    );
    assert_eq!(0, failed(&auto));
    assert!(
        used.blur_sigma > auto.conditioning_settings[0].blur_sigma * 1.9,
        "the blur was doubled at least once"
    );
    assert!(
        worst < 0.06,
        "worst one-frame motion of a static scene {worst}"
    );
    assert!(!status_of(&auto)
        .iter()
        .any(|s| has(*s, FrameStatus::DRIFT_FAILED)));

    // Without the escalation (the behaviour before): the measured blur alone finds no corners, every frame fails.
    let before = stabilization_analyzer::analyze(
        &request(AnalysisOptions {
            max_escalated_blur_sigma: 0.0,
            ..options(8)
        }),
        &provider,
        None,
        None,
    )
    .unwrap();
    println!(
        "without escalation: failed {} of {}",
        failed(&before),
        N - 1
    );
    assert_eq!(N - 1, failed(&before));
    assert!(before.path.path_pan().iter().all(|v| *v == 0.0));
}

// =====================================================================================
// Defect 8: Fixed with the values Automatic chose behaves like Automatic
// =====================================================================================

#[test]
fn defect8_fixed_with_the_values_of_automatic_reproduces_automatic() {
    let clip = SyntheticClip::new(Some(dark_full(12)));
    let auto = analyze(&clip, options(8), None);
    let c = &auto.conditioning;
    assert!(c.active());
    assert!(auto.conditioning_index.iter().skip(1).all(|i| *i == 0));

    let fixed = AnalysisOptions {
        conditioning: NoiseConditioning::Fixed,
        fixed_pedestal: c.pedestal,
        fixed_blur_sigma: c.blur_sigma,
        ..options(8)
    };
    let same = analyze(&clip, fixed.clone(), None);
    println!(
        "automatic: pedestal {} blur {:.3} floor {}; fixed: floor {}, failed {}, matches {}..{}",
        crate::format_general(c.pedestal, 5),
        c.blur_sigma,
        crate::format_general(c.response_floor, 4),
        crate::format_general(same.conditioning.response_floor, 4),
        failed(&same),
        same.match_counts.iter().skip(1).min().unwrap(),
        same.match_counts.iter().skip(1).max().unwrap()
    );
    assert_eq!(NoiseConditioning::Fixed, same.conditioning.mode);
    assert_equal_precision(c.response_floor, same.conditioning.response_floor, 6);
    assert!(same.conditioning.noise.is_some());
    assert_eq!(0, failed(&same));
    assert_eq!(auto.match_counts, same.match_counts);
    assert_eq!(auto.chained_motion_pan, same.chained_motion_pan);
    assert_eq!(auto.path.path_pan(), same.path.path_pan());
    assert_eq!(auto.path.path_tilt(), same.path.path_tilt());
    assert_eq!(auto.path.path_roll(), same.path.path_roll());

    // The fixed response threshold alone (what Fixed did before) leaves the conditioned picture without keypoints.
    let starved = analyze(
        &clip,
        AnalysisOptions {
            conditioned_keypoint_target: 0,
            ..fixed
        },
        None,
    );
    assert_eq!(11, failed(&starved));
}
