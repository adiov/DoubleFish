//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/SmoothingTests.cs.

use std::f64::consts::PI;

use super::dotnet_random::DotNetRandom;
use super::support::assert_equal_precision;
use crate::dotnet::{cmath, max_f64, min_f64};
use crate::{path_smoother, CorrectionStrength, SmoothingOptions, Trajectory};

const DEG: f64 = PI / 180.0;

fn random_path(n: usize, num: i32, den: i32, seed: i32) -> Trajectory {
    let mut random = DotNetRandom::new(seed);
    let (mut pan, mut tilt, mut roll) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 1..n {
        pan[i] = pan[i - 1] + (random.next_double() - 0.45) * 0.6; // drifting pan, tens of degrees over the clip
        tilt[i] = tilt[i - 1] + (random.next_double() - 0.5) * 0.3;
        roll[i] = roll[i - 1] + (random.next_double() - 0.5) * 0.2;
    }

    Trajectory::from_path(num, den, pan, tilt, roll).unwrap()
}

/// Index clamp of the C# helpers: `Math.Min(Math.Max(j, 0), n - 1)`.
fn at(path_deg: &[f64], j: i64) -> f64 {
    path_deg[j.max(0).min(path_deg.len() as i64 - 1) as usize]
}

// ---- independent restatement of note 05 section 5.3, written straight from the formulas ----

fn reference_box(path_deg: &[f64], i: usize, h: i32, single: bool) -> f64 {
    let mut sum = 0.0;
    for j in i as i64 - h as i64..=i as i64 + h as i64 {
        sum += at(path_deg, j) * DEG;
    }

    let mut mean = sum / (2 * h + 1) as f64;
    if single {
        mean = mean as f32 as f64;
    }

    let c = mean - path_deg[i] * DEG;
    max_f64(-90.0 * DEG, min_f64(90.0 * DEG, c)) / DEG
}

fn reference_gaussian(path_deg: &[f64], i: usize, h: i32, h0: i32, sigma_deg: f64) -> f64 {
    let p = |j: i64| at(path_deg, j) * DEG;
    let i = i as i64;
    let mut r = 0.0;
    for j in i - h0 as i64..=i + h0 as i64 {
        r += p(j);
    }

    r /= (2 * h0 + 1) as f64;
    let k = 1641.403175 / (sigma_deg * sigma_deg); // the note's constant (180/pi)^2 / 2
    let (mut numerator, mut denominator) = (0.0, 0.0);
    for j in i - h as i64..=i + h as i64 {
        let w = cmath::exp(-k * (p(j) - r) * (p(j) - r));
        numerator += w * p(j);
        denominator += w;
    }

    let c = numerator / denominator - p(i);
    max_f64(-90.0 * DEG, min_f64(90.0 * DEG, c)) / DEG
}

#[test]
fn windows_match_the_note_table() {
    // note 05 5.2 table: strength, fps, period, W, h, frames, h0
    let rows: [(CorrectionStrength, i32, i32, i32, i32, i32, i32, i32); 4] = [
        (
            CorrectionStrength::PrioritizeStability,
            30000,
            1001,
            301,
            301,
            150,
            301,
            30,
        ),
        (
            CorrectionStrength::PrioritizeStability,
            60000,
            1001,
            301,
            602,
            301,
            603,
            60,
        ),
        (
            CorrectionStrength::Standard,
            30000,
            1001,
            301,
            301,
            150,
            301,
            30,
        ),
        (
            CorrectionStrength::Standard,
            60000,
            1001,
            602,
            1204,
            602,
            1205,
            60,
        ),
    ];
    for (strength, num, den, period, window, half, frames, h0) in rows {
        let w = path_smoother::window(strength, num as f64 / den as f64, None).unwrap();
        assert_eq!(period, w.period);
        assert_eq!(window, w.window);
        assert_eq!(half, w.half_window);
        assert_eq!(frames, w.frames());
        assert_eq!(h0, w.reference_half_window);
    }
}

#[test]
fn open_parameters_of_standard_can_be_switched() {
    let fps = 60000.0 / 1001.0;
    let window = |options: SmoothingOptions| {
        path_smoother::window(CorrectionStrength::Standard, fps, Some(&options)).unwrap()
    };
    // hypothesis (sigma 15, h 301): base period instead of the adapted one
    assert_eq!(
        301,
        window(SmoothingOptions {
            standard_uses_adapted_period: false,
            ..SmoothingOptions::default()
        })
        .half_window
    );
    assert_eq!(
        123,
        window(SmoothingOptions {
            standard_half_window: Some(123),
            ..SmoothingOptions::default()
        })
        .half_window
    );
    // reader reports 60 instead of 59.94: window 1205 instead of 1204 (note 05 section 8 item 3b)
    assert_eq!(
        1205,
        window(SmoothingOptions {
            frame_rate_override: Some(60.0),
            ..SmoothingOptions::default()
        })
        .window
    );
}

#[test]
fn box_filter_equals_the_formula() {
    // The last row is shorter than every window: edge replication everywhere.
    for (num, den, n) in [
        (60000, 1001, 1050usize),
        (30000, 1001, 400),
        (60000, 1001, 200),
    ] {
        let path = random_path(n, num, den, 7);
        let smoothed =
            path_smoother::smooth(&path, CorrectionStrength::PrioritizeStability, None).unwrap();
        let h = path_smoother::window(CorrectionStrength::PrioritizeStability, path.fps(), None)
            .unwrap()
            .half_window;
        let mut worst = 0.0f64;
        for i in 0..n {
            worst = max_f64(
                worst,
                (smoothed.correction_pan()[i] - reference_box(path.path_pan(), i, h, true)).abs(),
            );
            worst = max_f64(
                worst,
                (smoothed.correction_tilt()[i] - reference_box(path.path_tilt(), i, h, true)).abs(),
            );
            worst = max_f64(
                worst,
                (smoothed.correction_roll()[i] - reference_box(path.path_roll(), i, h, true)).abs(),
            );
        }

        // The single-precision rounding of the mean can flip by one float ulp against a differently ordered sum:
        // 1 ulp of a 1-radian value is 6e-8 rad = 3.4e-6 deg. The note's acceptance bound is 1e-4 deg.
        assert!(worst < 1e-5, "worst difference {worst} deg");
        assert_eq!(CorrectionStrength::PrioritizeStability, smoothed.strength());
        // C#: Assert.Same (the path array is shared). Here the trajectory owns a copy: the values must be the same.
        assert_eq!(path.path_pan(), smoothed.path_pan());
    }
}

#[test]
fn standard_filter_equals_the_formula() {
    for (num, den, n, sigma) in [
        (60000, 1001, 1050usize, 15.0),
        (30000, 1001, 400, 15.0),
        (60000, 1001, 700, 5.0),
    ] {
        let path = random_path(n, num, den, 11);
        let options = SmoothingOptions {
            standard_sigma_degrees: sigma,
            ..SmoothingOptions::default()
        };
        let smoothed =
            path_smoother::smooth(&path, CorrectionStrength::Standard, Some(&options)).unwrap();
        let w = path_smoother::window(CorrectionStrength::Standard, path.fps(), Some(&options))
            .unwrap();
        let mut worst = 0.0f64;
        for i in 0..n {
            worst = max_f64(
                worst,
                (smoothed.correction_pan()[i]
                    - reference_gaussian(
                        path.path_pan(),
                        i,
                        w.half_window,
                        w.reference_half_window,
                        sigma,
                    ))
                .abs(),
            );
            worst = max_f64(
                worst,
                (smoothed.correction_tilt()[i]
                    - reference_gaussian(
                        path.path_tilt(),
                        i,
                        w.half_window,
                        w.reference_half_window,
                        sigma,
                    ))
                .abs(),
            );
            // roll: plain mean over the same window, no single-precision rounding
            worst = max_f64(
                worst,
                (smoothed.correction_roll()[i]
                    - reference_box(path.path_roll(), i, w.half_window, false))
                .abs(),
            );
        }

        assert!(worst < 1e-9, "worst difference {worst} deg");
    }
}

#[test]
fn constant_path_needs_no_correction_and_ramp_is_edge_replicated() {
    let n = 700;
    let constant = vec![3.0; n];
    let ramp: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
    let path = Trajectory::from_path(60000, 1001, constant.clone(), ramp, constant).unwrap();
    let s = path_smoother::smooth(&path, CorrectionStrength::PrioritizeStability, None).unwrap();
    for v in s.correction_pan() {
        assert!(v.abs() < 1e-5);
    }

    // Frame 0, h = 301: mean of 301 copies of ramp[0] = 0 and ramp[0..301] -> sum(0..301) * 0.01 / 603.
    let expected = (301.0 * 302.0 / 2.0) * 0.01 / 603.0;
    assert_equal_precision(expected, s.correction_tilt()[0], 5);
    // In the middle (frame 350: window 49..651 inside the clip) a linear ramp is its own mean.
    assert!(s.correction_tilt()[350].abs() < 1e-5);
}

#[test]
fn correction_is_clamped_to90_degrees() {
    let n = 700;
    let step: Vec<f64> = (0..n).map(|i| if i < 350 { 0.0 } else { 400.0 }).collect();
    let path = Trajectory::from_path(60000, 1001, step.clone(), vec![0.0; n], step).unwrap();
    let s = path_smoother::smooth(&path, CorrectionStrength::PrioritizeStability, None).unwrap();
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    assert_equal_precision(90.0, max(s.correction_pan()), 9);
    assert_equal_precision(-90.0, min(s.correction_pan()), 9);
    assert_equal_precision(90.0, max(s.correction_roll()), 9);
}

#[test]
fn standard_follows_a_deliberate_pan_but_averages_roll() {
    // A 60-degree pan step: samples on the far side are 4 sigma away and get almost no weight,
    // so "Standard" barely pulls across the step, while the box filter does. Roll has no such weighting.
    let n = 1050;
    let step: Vec<f64> = (0..n).map(|i| if i < 525 { 0.0 } else { 60.0 }).collect();
    let path = Trajectory::from_path(60000, 1001, step.clone(), vec![0.0; n], step).unwrap();
    let standard = path_smoother::smooth(&path, CorrectionStrength::Standard, None).unwrap();
    let stability =
        path_smoother::smooth(&path, CorrectionStrength::PrioritizeStability, None).unwrap();
    assert!(
        standard.correction_pan()[300].abs() < 0.05,
        "standard pan correction {}",
        standard.correction_pan()[300]
    );
    assert!(stability.correction_pan()[300] > 5.0);
    assert!(standard.correction_roll()[300] > 5.0);
}

#[test]
fn none_clears_the_correction() {
    let path = random_path(100, 30000, 1001, 7);
    let s = path_smoother::smooth(
        &path_smoother::smooth(&path, CorrectionStrength::Standard, None).unwrap(),
        CorrectionStrength::None,
        None,
    )
    .unwrap();
    for v in s.correction_pan() {
        assert_eq!(0.0, *v);
    }

    assert_eq!(CorrectionStrength::None, s.strength());
}
