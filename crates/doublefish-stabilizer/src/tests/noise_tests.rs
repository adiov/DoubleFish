//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/NoiseTests.cs.
//!
//! Dark, noisy footage: noise measurement, the conditioning derived from it, the fast blur, the quality gates
//! and the caller-made working picture. Scenes are synthetic; "dark" means an exposure at which the light is
//! of the size of the read noise, as in the target clip (median 6e-4 of full scale, read noise 2.1e-4).

use std::f64::consts::PI;
use std::sync::atomic::{AtomicI32, Ordering};

use super::dotnet_random::DotNetRandom;
use super::support::assert_equal_precision;
use crate::conditioning::{gaussian_blur, noise_estimator};
use crate::dotnet::{cmath, format_general, max_f64, min_f64};
use crate::keypoints::EyeKeypoints;
use crate::matching::RayPairs;
use crate::rotation_solver::{RotationSolver, SolveLimits, SolveResult};
use crate::stabilization_analyzer::{analyze, measure_conditioning};
use crate::synthetic::{SyntheticClip, SyntheticOptions, SyntheticTexture};
use crate::{
    luma_frames, motion_model, AdaptedParameters, AnalysisOptions, AnalysisResult, FrameProvider,
    FrameStatus, InputConditioning, LumaImage, Mat3, NoiseConditioning, SearchStage,
    StabilizerError, StereoLumaFrame,
};

const DEG: f64 = PI / 180.0;

fn options(threads: i32) -> AnalysisOptions {
    AnalysisOptions {
        max_threads: threads,
        enforce_minimum_length: false,
        ..AnalysisOptions::default()
    }
}

/// Dark scene at the real working size (eye image 2048 x 2160): signal 9e-5 of full scale at mid grey, read noise 2.1e-4, black-subtracted data.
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

/// The same kind of scene at a quarter of the size (eye image 1024 x 1080), a little darker.
fn dark_small(frames: i32) -> SyntheticOptions {
    SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: frames,
        exposure: 0.0003,
        read_noise: 0.00021,
        shot_noise: 0.0031,
        sensor_black: true,
        ..SyntheticOptions::default()
    }
}

fn small(frames: i32) -> SyntheticOptions {
    SyntheticOptions {
        source_width: 2048,
        source_height: 1080,
        frame_count: frames,
        ..SyntheticOptions::default()
    }
}

fn analyze_clip(
    clip: &SyntheticClip,
    options: AnalysisOptions,
) -> Result<AnalysisResult, StabilizerError> {
    analyze(
        &clip.create_request(Some(options)),
        &|f, h| clip.provide(f, h),
        None,
        None,
    )
}

fn analyze_with(
    clip: &SyntheticClip,
    options: AnalysisOptions,
    provider: &FrameProvider<'_>,
) -> Result<AnalysisResult, StabilizerError> {
    analyze(&clip.create_request(Some(options)), provider, None, None)
}

fn status(result: &AnalysisResult) -> &[FrameStatus] {
    result.path.status().expect("an analysed path has a status")
}

fn failed(result: &AnalysisResult) -> usize {
    status(result)
        .iter()
        .skip(1)
        .filter(|s| s.has(FrameStatus::FAILED))
        .count()
}

fn one_frame_error(result: &AnalysisResult, clip: &SyntheticClip) -> (f64, f64) {
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    let mut count = 0;
    for f in 1..result.path.frame_count() {
        if status(result)[f].has(FrameStatus::FAILED) {
            continue;
        }

        let e = max_f64(
            (result.chained_motion_pan[f] - clip.true_motion_pan[f]).abs(),
            max_f64(
                (result.chained_motion_tilt[f] - clip.true_motion_tilt[f]).abs(),
                (result.chained_motion_roll[f] - clip.true_motion_roll[f]).abs(),
            ),
        );
        sum += e * e;
        worst = max_f64(worst, e);
        count += 1;
    }

    (
        if count > 0 {
            (sum / count as f64).sqrt()
        } else {
            f64::NAN
        },
        worst,
    )
}

/// A picture of vertical stripes of the given levels with noise of variance gain * level + sigma^2 (not clamped at zero).
fn noisy_stripes(
    width: usize,
    height: usize,
    levels: &[f64],
    sigma: f64,
    gain: f64,
    seed: i32,
    scale: f64,
) -> LumaImage {
    let mut random = DotNetRandom::new(seed);
    let mut pixels = vec![0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let level = levels[x * levels.len() / width];
            let u1 = 1.0 - random.next_double();
            let u2 = random.next_double();
            let g = (-2.0 * cmath::ln(u1)).sqrt() * cmath::cos(2.0 * PI * u2);
            pixels[y * width + x] =
                (scale * (level + g * (gain * level + sigma * sigma).sqrt())) as f32;
        }
    }

    LumaImage::new(width as i32, height as i32, pixels, 0.0, 0.0, 1.0).unwrap()
}

fn in_range(value: f64, low: f64, high: f64) {
    assert!(
        value >= low && value <= high,
        "{value} is not in [{low}, {high}]"
    );
}

fn min_max(values: &[i32]) -> (i32, i32) {
    (
        *values.iter().skip(1).min().unwrap(),
        *values.iter().skip(1).max().unwrap(),
    )
}

fn max_of(values: &[f64]) -> f64 {
    values
        .iter()
        .skip(1)
        .fold(f64::NEG_INFINITY, |a, b| if *b > a { *b } else { a })
}

fn min_of(values: &[f64]) -> f64 {
    values
        .iter()
        .skip(1)
        .fold(f64::INFINITY, |a, b| if *b < a { *b } else { a })
}

/// Record equality of the C# `InputConditioning` (a NaN equals a NaN).
fn same_conditioning(a: &InputConditioning, b: &InputConditioning) -> bool {
    let same = |x: f64, y: f64| x == y || (x.is_nan() && y.is_nan());
    a.mode == b.mode
        && same(a.pedestal, b.pedestal)
        && same(a.blur_sigma, b.blur_sigma)
        && same(a.noise_level, b.noise_level)
        && same(a.response_floor, b.response_floor)
        && same(a.probe_plain_scatter_pixels, b.probe_plain_scatter_pixels)
        && same(
            a.probe_conditioned_scatter_pixels,
            b.probe_conditioned_scatter_pixels,
        )
        && same(a.probe_plain_error_degrees, b.probe_plain_error_degrees)
        && same(
            a.probe_conditioned_error_degrees,
            b.probe_conditioned_error_degrees,
        )
        && a.noise == b.noise
}

/// Bit-for-bit equality of two sequences of doubles that may hold NaN (xUnit's `Assert.Equal` on arrays).
fn assert_same_values(expected: &[f64], actual: &[f64]) {
    assert_eq!(expected.len(), actual.len());
    for i in 0..expected.len() {
        assert!(
            expected[i] == actual[i] || (expected[i].is_nan() && actual[i].is_nan()),
            "index {i}: {} against {}",
            expected[i],
            actual[i]
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn solve(
    solver: &RotationSolver,
    pairs: &RayPairs,
    stages: &[SearchStage],
    start: (f64, f64, f64),
    residual_limit: f64,
    pixel: f64,
    scatter_limit: f64,
    error_limit: f64,
) -> SolveResult {
    let limits = SolveLimits {
        residual_limit_degrees: residual_limit,
        pixel_angle_radians: pixel,
        scatter_limit_base_degrees: scatter_limit,
        error_limit_degrees: error_limit,
        mixed_range: None,
    };
    solver.solve(pairs, stages, start.0, start.1, start.2, &limits)
}

// =====================================================================================
// 1. Noise measurement from the picture alone
// =====================================================================================

#[test]
fn noise_estimate_recovers_read_noise_and_shot_gain_of_a_known_model() {
    // Variance = 0.15 * level + 3.3^2: the numbers of the target clip (README section 2a). One third of the picture unlit.
    let levels = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0,
        100.0, 130.0, 160.0, 200.0, 240.0, 280.0, 320.0, 360.0,
    ];
    let left = noisy_stripes(960, 480, &levels, 3.3, 0.15, 1, 1.0);
    let right = noisy_stripes(960, 480, &levels, 3.3, 0.15, 2, 1.0);
    let c = measure_conditioning(&[Some(StereoLumaFrame::new(left, right))], &options(8)).unwrap();
    let noise = c.noise.expect("noise");
    println!(
        "sigma {:.3} (true 3.3), gain {:.4} (true 0.15), dark level {:.3}, bins {}, blocks {}",
        noise.dark_noise_sigma, noise.shot_gain, noise.dark_level, noise.gain_bins, noise.blocks
    );
    in_range(noise.dark_noise_sigma, 3.3 * 0.95, 3.3 * 1.05);
    in_range(noise.shot_gain, 0.15 * 0.85, 0.15 * 1.15);
    in_range(noise.dark_level, -1.5, 0.5); // the darkest blocks of pure noise around 0 lie a little below 0
    assert_eq!(2, noise.pictures);
    assert!(noise.gain_bins >= 3);
}

#[test]
fn noise_estimate_pure_read_noise_gives_no_shot_gain_and_the_lower_quartile_constant_is_right() {
    let a = noisy_stripes(800, 400, &[50.0], 2.0, 0.0, 3, 1.0);
    let noise = measure_conditioning(&[Some(StereoLumaFrame::new(a.clone(), a))], &options(8))
        .unwrap()
        .noise
        .expect("noise");
    println!(
        "sigma {:.4} (true 2.0), gain {}, lower-quartile ratio {:.4}",
        noise.dark_noise_sigma,
        format_general(noise.shot_gain, 3),
        noise_estimator::lower_quartile_ratio()
    );
    in_range(noise.dark_noise_sigma, 2.0 * 0.97, 2.0 * 1.03);
    assert_eq!(0.0, noise.shot_gain); // one level only: no bin lies above the dark level
    in_range(noise_estimator::lower_quartile_ratio(), 0.80, 0.95);
}

#[test]
fn noise_estimate_is_not_fooled_by_picture_content() {
    // A frame of the default (bright, clean, textured) synthetic clip: read noise 0.004, shot 0.012 * sqrt(level).
    let clip = SyntheticClip::new(Some(small(4)));
    let frame = clip.provide(0, 1080).unwrap().unwrap();
    let noise = measure_conditioning(&[Some(frame)], &options(8))
        .unwrap()
        .noise
        .expect("noise");
    let truth = (0.004 * 0.004 + 0.012 * 0.012 * max_f64(noise.dark_level, 0.0)).sqrt();
    println!(
        "dark level {:.4}: sigma {:.5}, model {:.5}",
        noise.dark_level, noise.dark_noise_sigma, truth
    );
    in_range(noise.dark_noise_sigma, truth * 0.8, truth * 1.25);
}

#[test]
fn noise_estimate_ignores_constant_and_non_finite_blocks_and_needs_enough_blocks() {
    // constant picture: nothing to measure
    let flat = LumaImage::new(640, 320, vec![0.5f32; 640 * 320], 0.0, 0.0, 1.0).unwrap();
    let none = measure_conditioning(
        &[Some(StereoLumaFrame::new(flat.clone(), flat))],
        &options(8),
    )
    .unwrap();
    assert!(none.noise.is_none());
    assert!(!none.active());

    // NaN in some blocks, constant padding in others: the rest gives the right answer
    let mut noisy = noisy_stripes(800, 400, &[20.0], 1.5, 0.0, 5, 1.0);
    for y in 0..400 {
        for x in 0..160 {
            noisy.pixels[y * 800 + x] = 0.0;
        }

        noisy.pixels[y * 800 + 400 + (y % 8)] = if y % 16 < 8 { f32::NAN } else { f32::INFINITY };
    }

    let noise = measure_conditioning(
        &[Some(StereoLumaFrame::new(noisy.clone(), noisy)), None],
        &options(8),
    )
    .unwrap()
    .noise
    .expect("noise");
    println!("sigma {:.4} (true 1.5)", noise.dark_noise_sigma);
    in_range(noise.dark_noise_sigma, 1.5 * 0.95, 1.5 * 1.05);
}

// =====================================================================================
// 2. Pedestal and pre-blur derived from the measurement
// =====================================================================================

#[test]
fn conditioning_pedestal_and_blur_follow_the_noise_and_scale_with_the_data() {
    // The target clip in numbers: dark sigma 3.3, gain 0.15, most of the picture at the noise floor.
    let levels = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0,
        16.0, 20.0, 30.0, 40.0, 60.0, 100.0,
    ];
    let measure = |scale: f64| -> InputConditioning {
        let left = noisy_stripes(960, 480, &levels, 3.3, 0.15, 1, scale);
        let right = noisy_stripes(960, 480, &levels, 3.3, 0.15, 2, scale);
        measure_conditioning(&[Some(StereoLumaFrame::new(left, right))], &options(8)).unwrap()
    };

    let (unit, dark, bright) = (measure(1.0), measure(0.25), measure(8.0));
    println!(
        "x1: pedestal {:.3} blur {:.3} level {:.3} floor {}; x0.25: {:.3} / {:.3}; x8: {:.3} / {:.3}",
        unit.pedestal,
        unit.blur_sigma,
        unit.noise_level,
        format_general(unit.response_floor, 3),
        dark.pedestal,
        dark.blur_sigma,
        bright.pedestal,
        bright.blur_sigma
    );
    assert!(unit.active());

    // variance-stabilising pedestal sigma^2 / gain = 72.6 is far above the cap of 3.3 sigma: the cap applies
    let defaults = AnalysisOptions::default();
    assert_equal_precision(
        defaults.max_pedestal_sigmas * unit.noise.as_ref().unwrap().dark_noise_sigma,
        unit.pedestal,
        9,
    );
    in_range(unit.pedestal, 10.3, 11.5);
    in_range(unit.blur_sigma, 3.5, 6.5);
    assert!(unit.noise_level > defaults.target_noise_level);
    assert!(unit.response_floor > 0.0 && unit.response_floor < 1000.0);

    // the same picture in other units: the pedestal scales, the blur does not move
    assert_equal_precision(unit.pedestal * 0.25, dark.pedestal, 4);
    assert_equal_precision(unit.pedestal * 8.0, bright.pedestal, 2);
    assert_equal_precision(unit.blur_sigma, dark.blur_sigma, 4);
    assert_equal_precision(unit.blur_sigma, bright.blur_sigma, 4);

    // more noise at the same light: more blur; a lower target: more blur; limits respected
    let noisier = noisy_stripes(960, 480, &levels, 6.6, 0.15, 1, 1.0);
    let more = measure_conditioning(
        &[Some(StereoLumaFrame::new(noisier.clone(), noisier))],
        &options(8),
    )
    .unwrap();
    assert!(
        more.blur_sigma > unit.blur_sigma,
        "{} > {}",
        more.blur_sigma,
        unit.blur_sigma
    );
    let again = noisy_stripes(960, 480, &levels, 3.3, 0.15, 1, 1.0);
    let tighter = measure_conditioning(
        &[Some(StereoLumaFrame::new(again.clone(), again))],
        &AnalysisOptions {
            target_noise_level: 0.2,
            max_blur_sigma: 6.0,
            ..options(8)
        },
    )
    .unwrap();
    assert_equal_precision(6.0, tighter.blur_sigma, 9);
}

#[test]
fn conditioning_variance_stabilising_pedestal_is_used_below_the_cap() {
    // sigma 1, gain 0.5: sigma^2 / gain = 2 < 3.3 sigma
    let levels = [
        0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 40.0,
    ];
    let a = noisy_stripes(960, 480, &levels, 1.0, 0.5, 7, 1.0);
    let c = measure_conditioning(&[Some(StereoLumaFrame::new(a.clone(), a))], &options(8)).unwrap();
    let n = c.noise.clone().expect("noise");
    println!(
        "sigma {:.3} gain {:.3} pedestal {:.3}",
        n.dark_noise_sigma, n.shot_gain, c.pedestal
    );
    assert!(c.active());
    assert_equal_precision(
        n.dark_noise_sigma * n.dark_noise_sigma / n.shot_gain,
        c.pedestal,
        9,
    );
    in_range(c.pedestal, 1.5, 2.6);
}

#[test]
fn conditioning_fixed_and_off_are_taken_as_given() {
    let clip = SyntheticClip::new(Some(small(6)));
    let off = analyze_clip(
        &clip,
        AnalysisOptions {
            conditioning: NoiseConditioning::Off,
            ..options(8)
        },
    )
    .unwrap();
    assert!(!off.conditioning.active());
    assert_eq!(NoiseConditioning::Off, off.conditioning.mode);
    assert!(off.conditioning.noise.is_none());

    let fixed_mode = analyze_clip(
        &clip,
        AnalysisOptions {
            conditioning: NoiseConditioning::Fixed,
            fixed_pedestal: 0.01,
            fixed_blur_sigma: 1.5,
            ..options(8)
        },
    )
    .unwrap();
    assert!(fixed_mode.conditioning.active());
    assert_eq!(0.01, fixed_mode.conditioning.pedestal);
    assert_eq!(1.5, fixed_mode.conditioning.blur_sigma);
    assert_eq!(0, failed(&fixed_mode));
    assert_ne!(off.path.path_pan(), fixed_mode.path.path_pan()); // it really was applied
    let (rms, worst) = one_frame_error(&fixed_mode, &clip);
    assert!(
        worst < 0.01,
        "blurred clean clip: worst one-frame error {worst}"
    );
    println!("fixed pedestal 0.01 + blur 1.5 on the clean clip: one-frame error rms {rms:.5} worst {worst:.5}");
}

// =====================================================================================
// 3. The blur
// =====================================================================================

#[test]
fn gaussian_blur_equals_a_plain_reference_and_keeps_the_mean() {
    for sigma in [0.7, 2.0, 4.875] {
        const W: usize = 157; // not multiples of the vector width
        const H: usize = 93;
        let mut random = DotNetRandom::new(4);
        let mut source = vec![0f32; W * H];
        for value in source.iter_mut() {
            *value = (random.next_double() * 100.0 - 20.0) as f32;
        }

        let kernel = gaussian_blur::kernel(sigma);
        let r = kernel.len() as i64 - 1;
        assert_eq!(1.max((3.0 * sigma).ceil() as i64), r);
        assert_equal_precision(
            1.0,
            kernel[0] as f64 + 2.0 * kernel.iter().skip(1).map(|v| *v as f64).sum::<f64>(),
            5,
        );

        // reference: the same kernel, plain loops, clamped edges
        let (mut rows, mut expected) = (vec![0f64; W * H], vec![0f64; W * H]);
        for y in 0..H {
            for x in 0..W {
                let mut s = 0.0;
                for i in -r..=r {
                    s += kernel[i.unsigned_abs() as usize] as f64
                        * source[y * W + (x as i64 + i).clamp(0, W as i64 - 1) as usize] as f64;
                }

                rows[y * W + x] = s;
            }
        }

        for y in 0..H {
            for x in 0..W {
                let mut s = 0.0;
                for i in -r..=r {
                    s += kernel[i.unsigned_abs() as usize] as f64
                        * rows[(y as i64 + i).clamp(0, H as i64 - 1) as usize * W + x];
                }

                expected[y * W + x] = s;
            }
        }

        let (mut result, mut scratch) = (vec![0f32; W * H], vec![0f32; W * H]);
        gaussian_blur::apply(&source, &mut result, &mut scratch, W, H, &kernel);
        let mut worst = 0.0;
        for i in 0..result.len() {
            worst = max_f64(worst, (result[i] as f64 - expected[i]).abs());
        }

        assert!(
            worst < 2e-4,
            "largest difference from the reference {worst}"
        );

        // in place gives the same
        let mut in_place = source.clone();
        gaussian_blur::apply_in_place(&mut in_place, &mut scratch, W, H, &kernel);
        assert_eq!(result, in_place);

        // a constant stays a constant
        let mut constant = vec![3.25f32; W * H];
        gaussian_blur::apply_in_place(&mut constant, &mut scratch, W, H, &kernel);
        for v in &constant {
            assert_equal_precision(3.25, *v as f64, 4);
        }
    }
}

#[test]
fn gaussian_blur_reduces_white_noise_by_the_expected_factor() {
    const W: usize = 512;
    const H: usize = 512;
    let noise = noisy_stripes(W, H, &[0.0], 1.0, 0.0, 9, 1.0);
    let (mut result, mut scratch) = (vec![0f32; W * H], vec![0f32; W * H]);
    gaussian_blur::apply(
        &noise.pixels,
        &mut result,
        &mut scratch,
        W,
        H,
        &gaussian_blur::kernel(4.0),
    );
    let mut sum = 0.0;
    let mut count = 0;
    for y in 32..H - 32 {
        for x in 32..W - 32 {
            sum += result[y * W + x] as f64 * result[y * W + x] as f64;
            count += 1;
        }
    }

    let factor = (sum / count as f64).sqrt();
    let expected = 1.0 / (2.0 * PI.sqrt() * 4.0); // 0.0705
    println!("noise factor of sigma 4: {factor:.4}, expected {expected:.4}");
    in_range(factor, expected * 0.85, expected * 1.15);
}

// =====================================================================================
// 4. Dark noisy footage end to end
// =====================================================================================

#[test]
fn dark_noisy_clip_is_tracked_with_automatic_conditioning_and_fails_completely_without() {
    let clip = SyntheticClip::new(Some(dark_full(12)));
    let auto = analyze_clip(&clip, options(8)).unwrap();
    let c = &auto.conditioning;
    let (rms, worst) = one_frame_error(&auto, &clip);
    println!(
        "automatic: pedestal {}, blur {:.2}, noise level {:.2}, floor {}; early frames: plain {:.1} px, conditioned {:.2} px",
        format_general(c.pedestal, 4),
        c.blur_sigma,
        c.noise_level,
        format_general(c.response_floor, 3),
        c.probe_plain_scatter_pixels,
        c.probe_conditioned_scatter_pixels
    );
    let (lowest, highest) = min_max(&auto.match_counts);
    println!(
        "automatic: failed {}, matches {lowest}..{highest}, residual {:.3} deg, one-frame error rms {rms:.4} worst {worst:.4}",
        failed(&auto),
        max_of(&auto.median_residual_degrees)
    );

    assert!(c.active());
    assert_eq!(NoiseConditioning::Automatic, c.mode);
    in_range(
        c.noise.as_ref().unwrap().dark_noise_sigma,
        0.00021 * 0.9,
        0.00021 * 1.1,
    );
    in_range(c.pedestal, 0.0005, 0.0009); // 3.3 sigma
    in_range(c.blur_sigma, 3.0, 8.0);
    assert!(
        c.probe_plain_scatter_pixels > 4.0,
        "the plain picture must be seen to fail on the early frames"
    );
    assert!(c.probe_conditioned_scatter_pixels < 2.0);
    assert_eq!(0, failed(&auto));
    assert!(!status(&auto)
        .iter()
        .any(|s| s.has(FrameStatus::DRIFT_FAILED)));
    assert!(
        rms < 0.03 && worst < 0.05,
        "one-frame error rms {rms} worst {worst}"
    );

    // Without conditioning nothing can be matched properly, and the gates say so: every frame fails, the path stays 0.
    let off = analyze_clip(
        &clip,
        AnalysisOptions {
            conditioning: NoiseConditioning::Off,
            ..options(8)
        },
    )
    .unwrap();
    let (lowest, highest) = min_max(&off.match_counts);
    println!(
        "off: failed {}, matches {lowest}..{highest}, residual {:.2}..{:.2} deg",
        failed(&off),
        min_of(&off.median_residual_degrees),
        max_of(&off.median_residual_degrees)
    );
    assert!(lowest > 100, "plenty of (wrong) matches");
    assert_eq!(11, failed(&off));
    for v in off
        .path
        .path_pan()
        .iter()
        .chain(off.path.path_tilt())
        .chain(off.path.path_roll())
    {
        assert_eq!(0.0, *v);
    }

    // The adaptive threshold is what gives the conditioned picture its keypoints.
    let fixed_threshold = analyze_clip(
        &clip,
        AnalysisOptions {
            conditioned_keypoint_target: 0,
            ..options(8)
        },
    )
    .unwrap();
    println!(
        "fixed threshold only: conditioning active {}, failed {}",
        fixed_threshold.conditioning.active(),
        failed(&fixed_threshold)
    );
    assert_eq!(11, failed(&fixed_threshold));
}

#[test]
fn dark_noisy_clip_a_darker_and_a_brighter_copy_get_the_same_blur_and_a_scaled_pedestal() {
    // The same sensor data in other units (signal and noise scaled together): nothing but the pedestal may change.
    let clip = SyntheticClip::new(Some(dark_full(6)));
    let scaled =
        |f: i32, height: i32, k: f32| -> Result<Option<StereoLumaFrame>, crate::ProviderError> {
            let frame = clip.provide(f, height)?.unwrap();
            let scale = |image: &LumaImage| {
                LumaImage::new(
                    image.width,
                    image.height,
                    image.pixels.iter().map(|v| v * k).collect(),
                    image.origin_x,
                    image.origin_y,
                    image.scale,
                )
            };
            Ok(Some(StereoLumaFrame::new(
                scale(&frame.left)?,
                scale(&frame.right)?,
            )))
        };

    let unit = analyze_clip(&clip, options(8)).unwrap();
    let dark = analyze_with(&clip, options(8), &|f, h| scaled(f, h, 0.25)).unwrap();
    let bright = analyze_with(&clip, options(8), &|f, h| scaled(f, h, 8.0)).unwrap();
    println!(
        "pedestal x1 {}, x0.25 {}, x8 {}; blur {:.3} / {:.3} / {:.3}",
        format_general(unit.conditioning.pedestal, 5),
        format_general(dark.conditioning.pedestal, 5),
        format_general(bright.conditioning.pedestal, 5),
        unit.conditioning.blur_sigma,
        dark.conditioning.blur_sigma,
        bright.conditioning.blur_sigma
    );
    assert!(unit.conditioning.active());
    assert_equal_precision(
        unit.conditioning.pedestal * 0.25,
        dark.conditioning.pedestal,
        8,
    );
    assert_equal_precision(
        unit.conditioning.pedestal * 8.0,
        bright.conditioning.pedestal,
        6,
    );
    assert_equal_precision(
        unit.conditioning.blur_sigma,
        dark.conditioning.blur_sigma,
        3,
    );
    assert_equal_precision(
        unit.conditioning.blur_sigma,
        bright.conditioning.blur_sigma,
        3,
    );
    assert_eq!(0, failed(&dark));
    assert_eq!(0, failed(&bright));
    for f in 0..6 {
        assert_equal_precision(unit.path.path_pan()[f], dark.path.path_pan()[f], 3);
        assert_equal_precision(unit.path.path_pan()[f], bright.path.path_pan()[f], 3);
        assert_equal_precision(unit.path.path_roll()[f], bright.path.path_roll()[f], 3);
    }
}

#[test]
fn dark_noisy_clip_result_does_not_depend_on_the_thread_count_and_every_frame_is_asked_for_once() {
    let clip = SyntheticClip::new(Some(dark_small(26)));
    let calls: Vec<AtomicI32> = (0..26).map(|_| AtomicI32::new(0)).collect();
    let one = analyze_with(&clip, options(1), &|f, h| {
        calls[f as usize].fetch_add(1, Ordering::SeqCst);
        clip.provide(f, h)
    })
    .unwrap();
    for c in &calls {
        assert_eq!(1, c.load(Ordering::SeqCst));
    }

    assert!(one.conditioning.active());
    let (three, eight) = (
        analyze_clip(&clip, options(3)).unwrap(),
        analyze_clip(&clip, options(8)).unwrap(),
    );
    assert!(same_conditioning(&one.conditioning, &three.conditioning));
    assert!(same_conditioning(&one.conditioning, &eight.conditioning));
    assert_eq!(one.path.path_pan(), three.path.path_pan());
    assert_eq!(one.path.path_tilt(), eight.path.path_tilt());
    assert_eq!(one.path.path_roll(), eight.path.path_roll());
    assert_eq!(one.match_counts, eight.match_counts);
    assert_eq!(one.path.status(), eight.path.status());
}

#[test]
fn dark_noisy_clip_a_missing_early_frame_does_not_stop_the_measurement() {
    let clip = SyntheticClip::new(Some(dark_full(8)));
    let result = analyze_with(&clip, options(8), &|f, h| {
        if f == 1 {
            Ok(None)
        } else {
            clip.provide(f, h)
        }
    })
    .unwrap();
    assert!(result.conditioning.active());
    assert_eq!(6, result.conditioning.noise.as_ref().unwrap().pictures); // frames 0, 2, 3
    assert!(status(&result)[1].has(FrameStatus::FAILED));
    assert!(status(&result)[2].has(FrameStatus::FAILED));
    assert!(!status(&result)
        .iter()
        .skip(3)
        .any(|s| s.has(FrameStatus::FAILED)));
}

// =====================================================================================
// 5. Bright, clean footage is left exactly as it was
// =====================================================================================

#[test]
fn clean_clip_automatic_equals_off_bit_for_bit() {
    // the last row: noise x5: read 2 %, shot 6 %
    for (texture, noise_factor) in [
        (SyntheticTexture::Blocks, 1.0),
        (SyntheticTexture::Fractal, 1.0),
        (SyntheticTexture::Blocks, 5.0),
    ] {
        let clip = SyntheticClip::new(Some(SyntheticOptions {
            texture,
            read_noise: 0.004 * noise_factor,
            shot_noise: 0.012 * noise_factor,
            ..small(24)
        }));
        let auto = analyze_clip(&clip, options(8)).unwrap();
        let off = analyze_clip(
            &clip,
            AnalysisOptions {
                conditioning: NoiseConditioning::Off,
                ..options(8)
            },
        )
        .unwrap();
        let c = &auto.conditioning;
        println!(
            "{texture:?} noise x{noise_factor}: predicted noise level {:.3}, early frames plain {:.2} px; active {}",
            c.noise_level,
            c.probe_plain_scatter_pixels,
            c.active()
        );
        assert!(!c.active());
        assert!(c.noise.is_some());
        assert_eq!(off.path.path_pan(), auto.path.path_pan());
        assert_eq!(off.path.path_tilt(), auto.path.path_tilt());
        assert_eq!(off.path.path_roll(), auto.path.path_roll());
        assert_eq!(off.chained_motion_pan, auto.chained_motion_pan);
        assert_eq!(off.match_counts, auto.match_counts);
        assert_same_values(&off.median_residual_degrees, &auto.median_residual_degrees);
        assert_eq!(off.path.status(), auto.path.status());
        assert_eq!(0, failed(&auto));
    }
}

// =====================================================================================
// 6. The gates: a solve that is wrong does not pass
// =====================================================================================

#[test]
fn gate_loose_matches_that_pass_the_radius_gate_are_rejected_by_the_pixel_gate() {
    // Texture at 2 % under 1 % read noise, no conditioning: the matches are real but their positions are set
    // by noise (median residual 3.6 to 5.6 working pixels). The radius gate alone accepts them.
    let clip = SyntheticClip::new(Some(SyntheticOptions {
        texture_contrast: 0.02,
        read_noise: 0.01,
        ..small(30)
    }));
    let off = AnalysisOptions {
        conditioning: NoiseConditioning::Off,
        ..options(8)
    };
    let radius_only = analyze_clip(
        &clip,
        AnalysisOptions {
            max_scatter_pixels: f64::INFINITY,
            max_motion_error_degrees: f64::INFINITY,
            ..off.clone()
        },
    )
    .unwrap();
    let (rms_before, worst_before) = one_frame_error(&radius_only, &clip);
    assert_eq!(0, failed(&radius_only));
    assert!(
        worst_before > 0.08,
        "the scene must give wrong motions for this test to mean anything (worst {worst_before})"
    );

    let gated = analyze_clip(&clip, off).unwrap();
    let (rms_after, worst_after) = one_frame_error(&gated, &clip);
    println!(
        "radius gate only: failed 0, one-frame error rms {rms_before:.4} worst {worst_before:.4}; all gates: failed {} of 29, error of the frames that pass rms {rms_after:.4} worst {worst_after:.4}",
        failed(&gated)
    );
    assert!(failed(&gated) >= 20);
    for f in 1..30 {
        let (residual, scatter, limit) = (
            gated.median_residual_degrees[f],
            gated.match_scatter_degrees[f],
            gated.scatter_limit_degrees[f],
        );
        // reported as measured, not capped: true and chance matches mixed give a scatter above the residual
        assert!(
            scatter >= residual * 0.7,
            "frame {f}: scatter {scatter} against residual {residual}"
        );
        assert_equal_precision(1.648, gated.residual_limit_degrees[f], 3);
        assert_eq!(
            min_f64(scatter, residual) > limit,
            status(&gated)[f].has(FrameStatus::FAILED)
        ); // the gate tests the smaller one
        in_range(limit, 0.58, 0.70); // 3 working pixels of 0.196 degrees + 0.03 per degree turned
        if !status(&gated)[f].has(FrameStatus::FAILED) {
            let e = max_f64(
                (gated.chained_motion_pan[f] - clip.true_motion_pan[f]).abs(),
                (gated.chained_motion_tilt[f] - clip.true_motion_tilt[f]).abs(),
            );
            assert!(e < 0.05, "frame {f} passed with error {e}");
        }
    }

    for s in status(&gated)
        .iter()
        .filter(|s| s.has(FrameStatus::DRIFT_ANCHOR))
    {
        assert!(s.has(FrameStatus::DRIFT_FAILED));
    }
}

/// Ray pairs of a rotation with Gaussian scatter of the given size (degrees per axis) on the later ray.
fn scattered(previous_to_current: Mat3, count: usize, scatter_degrees: f64, seed: i32) -> RayPairs {
    let mut random = DotNetRandom::new(seed);
    let mut pairs = RayPairs::new();
    let mut a = EyeKeypoints::new(count);
    let mut b = EyeKeypoints::new(count);
    let gauss = |random: &mut DotNetRandom| {
        let radius = (-2.0 * cmath::ln(1.0 - random.next_double())).sqrt();
        radius * cmath::cos(2.0 * PI * random.next_double())
    };
    for i in 0..count {
        let theta = cmath::acos(1.0 - 0.8 * random.next_double());
        let phi = random.next_double() * 2.0 * PI;
        let (x, y, z) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let (mut bx, mut by, bz) = previous_to_current.apply(x, y, z);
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

fn rotation(pan: f64, tilt: f64, roll: f64) -> Mat3 {
    motion_model::previous_to_current(pan, tilt, roll, None)
}

#[test]
fn gate_solver_applies_the_pixel_limit_the_rotation_allowance_and_the_error_limit() {
    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let solver = RotationSolver::new(&options);
    const PIXEL: f64 = 0.098 * DEG; // one working pixel of the target clip
    let pixel_limit = options.max_scatter_pixels * 0.098; // 0.294 degrees
    let inf = f64::INFINITY;

    // tight matches: pass everything
    let tight = scattered(rotation(0.3, -0.2, 0.1), 400, 0.03, 1);
    let good = solve(
        &solver,
        &tight,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
    );
    assert!(good.ok);
    assert!((good.pan - 0.3).abs() < 0.01 && (good.tilt + 0.2).abs() < 0.01);
    in_range(
        good.scatter_limit_degrees,
        pixel_limit,
        pixel_limit + 0.03 * 0.5,
    );
    assert_equal_precision(1.65, good.residual_limit_degrees, 9);
    in_range(
        good.scatter_degrees,
        good.median_residual_degrees * 0.7,
        good.median_residual_degrees,
    );

    // loose matches (median residual about 0.7 degrees = 7 pixels): inside the radius gate of 1.65, outside the pixel gate
    let loose = scattered(rotation(0.3, -0.2, 0.1), 1200, 0.75, 2);
    let radius_only = solve(
        &solver,
        &loose,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        inf,
        inf,
    );
    let both = solve(
        &solver,
        &loose,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        inf,
    );
    println!(
        "loose matches: median residual {:.3} deg, radius gate only ok = {}, with pixel gate ok = {}",
        radius_only.median_residual_degrees, radius_only.ok, both.ok
    );
    in_range(radius_only.median_residual_degrees, 0.6, 1.3);
    assert!(radius_only.ok);
    assert!(!both.ok);
    assert_eq!(0.0, both.pan);
    assert_equal_precision(
        radius_only.median_residual_degrees,
        both.median_residual_degrees,
        9,
    ); // the diagnostics stay

    // the same looseness after a long turn (drift solve during a pan): the allowance of 0.03 degrees per degree admits it
    let turned = scattered(rotation(19.5, 0.0, 0.0), 1200, 0.5, 3);
    let long_solve = solve(
        &solver,
        &turned,
        &adapted.long_stages,
        (19.5, 0.0, 0.0),
        2.25,
        PIXEL,
        pixel_limit,
        inf,
    );
    let still = scattered(rotation(0.0, 0.0, 0.0), 1200, 0.5, 3);
    let short_solve = solve(
        &solver,
        &still,
        &adapted.long_stages,
        (0.0, 0.0, 0.0),
        2.25,
        PIXEL,
        pixel_limit,
        inf,
    );
    println!(
        "scatter 0.5 deg: after 19.5 deg residual {:.3} scatter {:.3} limit {:.3}; without turn limit {:.3}",
        long_solve.median_residual_degrees, long_solve.scatter_degrees, long_solve.scatter_limit_degrees, short_solve.scatter_limit_degrees
    );
    assert!(long_solve.ok);
    in_range(
        long_solve.scatter_limit_degrees,
        pixel_limit + 0.03 * 19.0,
        pixel_limit + 0.03 * 20.5,
    );
    assert!(!short_solve.ok);

    // few matches of moderate looseness: residual inside both gates, but the motion is not known well enough
    let few = scattered(rotation(0.3, -0.2, 0.1), 30, 0.2, 4);
    let without_error_gate = solve(
        &solver,
        &few,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        inf,
    );
    let with_error_gate = solve(
        &solver,
        &few,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
    );
    let expected = RotationSolver::estimated_error(without_error_gate.median_residual_degrees, 30);
    println!(
        "30 matches, residual {:.3}: expected error {expected:.4} deg",
        without_error_gate.median_residual_degrees
    );
    assert!(without_error_gate.ok);
    assert!(expected > options.max_motion_error_degrees);
    assert!(!with_error_gate.ok);
    // many matches of the same looseness: accepted
    let many = scattered(rotation(0.3, -0.2, 0.1), 2000, 0.2, 5);
    assert!(
        solve(
            &solver,
            &many,
            &adapted.stages,
            (0.0, 0.0, 0.0),
            1.65,
            PIXEL,
            pixel_limit,
            options.max_motion_error_degrees
        )
        .ok
    );
}

#[test]
fn gate_a_motion_beyond_the_search_range_stays_saturated_but_noise_on_the_border_fails() {
    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let solver = RotationSolver::new(&options);
    const PIXEL: f64 = 0.098 * DEG;
    let pixel_limit = options.max_scatter_pixels * 0.098;

    // True pan 3.5 degrees per frame, tight matches: the confined search stops at 2.998. The residual of the
    // reported motion is the shortfall (about 0.5 degrees, above the scatter limit); neighbouring matches agree.
    let beyond = scattered(rotation(3.5, 0.0, 0.0), 800, 0.03, 6);
    let saturated = solve(
        &solver,
        &beyond,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
    );
    println!(
        "3.5 deg/frame: reported pan {:.3}, residual {:.3}, scatter {:.3} (limit {:.3}), ok {}, at limit {}",
        saturated.pan, saturated.median_residual_degrees, saturated.scatter_degrees, saturated.scatter_limit_degrees, saturated.ok, saturated.at_limit
    );
    assert!(saturated.ok);
    assert!(saturated.at_limit);
    assert_equal_precision(2.998, saturated.pan, 3);
    assert!(
        saturated.median_residual_degrees > saturated.scatter_limit_degrees,
        "the shortfall alone exceeds the scatter limit"
    );
    assert!(
        saturated.scatter_degrees < 0.1,
        "neighbouring matches share the shortfall: scatter {}",
        saturated.scatter_degrees
    );

    // The same shortfall with loose matches (scatter 0.75 degrees): rejected.
    let loose = scattered(rotation(3.5, 0.0, 0.0), 800, 0.75, 7);
    let rejected = solve(
        &solver,
        &loose,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
    );
    println!(
        "3.5 deg/frame, loose: residual {:.3}, ok {}",
        rejected.median_residual_degrees, rejected.ok
    );
    assert!(!rejected.ok);
}

#[test]
fn gate_a_displacement_that_neighbours_share_is_not_scatter() {
    // Tight matches whose displacement changes smoothly across the picture (as the parallax of a scene with
    // depth does when the camera also moves sideways): no rotation explains them, so the residual is large,
    // but the matches are good. The scatter gate must leave such a solve to the radius gate, as before the
    // scatter gate existed.
    let options = options(8);
    let adapted = AdaptedParameters::compute(&options, 60000.0 / 1001.0).unwrap();
    let solver = RotationSolver::new(&options);
    const PIXEL: f64 = 0.098 * DEG;
    let pixel_limit = options.max_scatter_pixels * 0.098;
    let mut random = DotNetRandom::new(8);
    let mut pairs = RayPairs::new();
    let mut a = EyeKeypoints::new(1600);
    let mut b = EyeKeypoints::new(1600);
    for i in 0..1600 {
        let theta = cmath::acos(1.0 - 0.8 * random.next_double());
        let phi = random.next_double() * 2.0 * PI;
        let (x, y, z) = (
            cmath::sin(theta) * cmath::cos(phi),
            cmath::sin(theta) * cmath::sin(phi),
            -cmath::cos(theta),
        );
        let (bx, by, bz) = rotation(0.3 + 2.0 * y, 0.0, 0.0).apply(x, y, z); // more apparent pan towards the top
        (a.rx[i], a.ry[i], a.rz[i]) = (x as f32, y as f32, z as f32);
        let noisy_x = (bx + (random.next_double() - 0.5) * 2e-4) as f32;
        let noisy_y = (by + (random.next_double() - 0.5) * 2e-4) as f32;
        (b.rx[i], b.ry[i], b.rz[i]) = (noisy_x, noisy_y, bz as f32);
        pairs.add(&a, i, &b, i);
    }

    let result = solve(
        &solver,
        &pairs,
        &adapted.stages,
        (0.0, 0.0, 0.0),
        1.65,
        PIXEL,
        pixel_limit,
        options.max_motion_error_degrees,
    );
    println!(
        "scene with depth: pan {:.3}, residual {:.3} deg, scatter {:.4} deg (limit {:.3}), ok {}",
        result.pan,
        result.median_residual_degrees,
        result.scatter_degrees,
        result.scatter_limit_degrees,
        result.ok
    );
    assert!(
        result.median_residual_degrees > result.scatter_limit_degrees,
        "the residual alone would fail a 3-pixel limit"
    );
    assert!(result.scatter_degrees < 0.05);
    assert!(result.ok);
}

// =====================================================================================
// 7. Caller-made working pictures
// =====================================================================================

#[test]
fn working_picture_helpers_give_the_geometry_of_an_integer_shrink() {
    // an 8 x 4 "source frame" whose working picture (4 x 2, one value per 2 x 2 cell) the caller made itself
    let working = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let frame = luma_frames::from_working_picture(&working, 4, 2, 8, 4, true).unwrap();
    assert_eq!(2, frame.left.width);
    assert_eq!(2, frame.left.height);
    assert_eq!(vec![3f32, 4.0, 7.0, 8.0], frame.left.pixels); // left eye = right half of the frame
    assert_eq!(vec![1f32, 2.0, 5.0, 6.0], frame.right.pixels);
    assert_eq!(4.0, frame.left.origin_x);
    assert_eq!(0.0, frame.right.origin_x);
    assert_eq!(2.0, frame.left.scale);
    assert_eq!(4.5, frame.left.to_source_x(0.0)); // centre of the 2 x 2 cell

    // the same as shrinking the full frame with the module's own helper
    let mut full = vec![0f32; 8 * 4];
    for y in 0..4 {
        for x in 0..8 {
            full[y * 8 + x] = working[(y / 2) * 4 + x / 2];
        }
    }

    let shrunk = luma_frames::from_full_frame(&full, 8, 4, 2, true).unwrap();
    assert_eq!(shrunk.left.pixels, frame.left.pixels);
    assert_eq!(shrunk.left.origin_x, frame.left.origin_x);
    assert_eq!(shrunk.left.scale, frame.left.scale);
    assert_eq!(shrunk.right.origin_x, frame.right.origin_x);

    // separate eye pictures, not copied (the C# checks reference identity; here: the same buffer)
    let halves = || (vec![1f32, 2.0, 5.0, 6.0], vec![3f32, 4.0, 7.0, 8.0]);
    let (left_half, right_half) = halves();
    let (left_ptr, right_ptr) = (left_half.as_ptr(), right_half.as_ptr());
    let eyes = luma_frames::from_working_eyes(left_half, right_half, 2, 2, 8, 4, true).unwrap();
    assert_eq!(right_ptr, eyes.left.pixels.as_ptr());
    assert_eq!(left_ptr, eyes.right.pixels.as_ptr());
    assert_eq!(vec![3f32, 4.0, 7.0, 8.0], eyes.left.pixels);
    assert_eq!(4.0, eyes.left.origin_x);
    let (left_half, right_half) = halves();
    let left_ptr = left_half.as_ptr();
    let swapped = luma_frames::from_working_eyes(left_half, right_half, 2, 2, 8, 4, false).unwrap();
    assert_eq!(left_ptr, swapped.left.pixels.as_ptr());
    let (_, right_half) = halves();

    // not an integer reduction of the source frame, or too few samples
    assert!(matches!(
        luma_frames::from_working_picture(&working, 4, 2, 8, 5, true),
        Err(StabilizerError::Argument(_))
    ));
    assert!(matches!(
        luma_frames::from_working_picture(&working, 4, 2, 12, 4, true),
        Err(StabilizerError::Argument(_))
    ));
    assert!(matches!(
        luma_frames::from_working_picture(&[0f32; 7], 4, 2, 8, 4, true),
        Err(StabilizerError::Argument(_))
    ));
    assert!(matches!(
        luma_frames::from_working_eyes(vec![0f32; 3], right_half, 2, 2, 8, 4, true),
        Err(StabilizerError::Argument(_))
    ));
}

#[test]
fn working_picture_analysis_accepts_it_and_gives_the_same_path() {
    // The provider hands over pictures it made at the working size itself (as a RAW decoder at one value per 2 x 2 cell does).
    let clip = SyntheticClip::new(Some(small(12)));
    let direct = analyze_clip(&clip, options(8)).unwrap();
    let wrapped = analyze_with(&clip, options(8), &|f, h| {
        let frame = clip.provide(f, h)?.unwrap();
        let (ew, hu) = (frame.left.width as usize, h as usize);
        let mut pair = vec![0f32; 2 * ew * hu];
        for y in 0..hu {
            pair[y * 2 * ew..y * 2 * ew + ew]
                .copy_from_slice(&frame.right.pixels[y * ew..(y + 1) * ew]); // right eye = left half
            pair[y * 2 * ew + ew..(y + 1) * 2 * ew]
                .copy_from_slice(&frame.left.pixels[y * ew..(y + 1) * ew]);
        }

        Ok(Some(luma_frames::from_working_picture(
            &pair,
            2 * ew as i32,
            h,
            2048,
            1080,
            true,
        )?))
    })
    .unwrap();
    assert_eq!(1080, direct.working_height);
    assert_eq!(direct.path.path_pan(), wrapped.path.path_pan());
    assert_eq!(direct.path.path_roll(), wrapped.path.path_roll());

    // a picture of another size is still an error
    let big = SyntheticClip::new(Some(SyntheticOptions {
        frame_count: 4,
        ..SyntheticOptions::default()
    }));
    let error = analyze(
        &big.create_request(Some(options(8))),
        &|_, _| {
            Ok(Some(luma_frames::from_working_eyes(
                vec![0f32; 1024 * 1080],
                vec![0f32; 1024 * 1080],
                1024,
                1080,
                8192,
                4320,
                true,
            )?))
        },
        None,
        None,
    );
    assert!(matches!(error, Err(StabilizerError::InvalidData(_))));
}

// =====================================================================================
// 8. Options
// =====================================================================================

#[test]
fn options_new_members_are_validated() {
    let clip = SyntheticClip::new(Some(small(4)));
    let bad = |options: AnalysisOptions| {
        let error = analyze_clip(&clip, options).expect_err("an unusable option must be refused");
        assert!(error.is_argument(), "{error:?}");
    };
    bad(AnalysisOptions {
        max_scatter_pixels: 0.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        max_motion_error_degrees: 0.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        scatter_allowance_per_degree: -1.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        noise_estimation_frames: 0,
        ..options(8)
    });
    bad(AnalysisOptions {
        noise_estimation_frames: 5,
        ..options(8)
    });
    bad(AnalysisOptions {
        target_noise_level: 0.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        max_pedestal_sigmas: 0.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        min_blur_sigma: 3.0,
        max_blur_sigma: 2.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        max_blur_sigma: 40.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        fixed_blur_sigma: -1.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        fixed_pedestal: f64::NAN,
        ..options(8)
    });
    bad(AnalysisOptions {
        conditioned_keypoint_target: -1,
        ..options(8)
    });
    bad(AnalysisOptions {
        noise_floor_factor: 0.0,
        ..options(8)
    });
    bad(AnalysisOptions {
        probe_healthy_scatter_pixels: -1.0,
        ..options(8)
    });
    // `Conditioning = (NoiseConditioning)7` (an undefined enumeration value) cannot be expressed in Rust.
    analyze_clip(
        &clip,
        AnalysisOptions {
            max_scatter_pixels: f64::INFINITY,
            max_motion_error_degrees: f64::INFINITY,
            noise_estimation_frames: 1,
            ..options(8)
        },
    )
    .unwrap();
}
