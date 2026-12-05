//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/PathSmoother.cs.

use std::f64::consts::PI;

use crate::analysis_options::AdaptedParameters;
use crate::dotnet::{clamp_f64, cmath};
use crate::error::{out_of_range, StabilizerError};
use crate::trajectory::{CorrectionStrength, Trajectory};

/// Parameters of the path smoothing (note 05 section 5). Defaults reproduce what the note says a
/// cache written by the current reference version yields for an image-only clip.
#[derive(Clone, Debug, PartialEq)]
pub struct SmoothingOptions {
    /// period P at 29.97 fps. 301.
    pub base_period: i32,

    /// OPEN (note 05 section 8 item 2a). "Standard": sigma of the angle-Gaussian in degrees.
    /// Note value for image-only clips: 15 (corr_sigma).
    pub standard_sigma_degrees: f64,

    /// OPEN (note 05, 5.1 / section 8 item 2a). "Standard": true = the filter is given the fps-ADAPTED
    /// period (602 at 59.94 fps) and scales it by fps / 29.97 again (W = 1204, half-window 602).
    /// False = the base period (W = 602, half-window 301).
    pub standard_uses_adapted_period: bool,

    /// OPEN: overrides the "Standard" half-window h (frames each side) when set.
    pub standard_half_window: Option<i32>,

    /// Overrides the "Prioritize Stability" half-window when set.
    pub stability_half_window: Option<i32>,

    /// OPEN (note 05 section 8 item 3b): the frame rate the filter sees. `None` = numerator / denominator of the clip.
    pub frame_rate_override: Option<f64>,

    /// Clamp of every correction component, degrees. 90.
    pub clamp_degrees: f64,

    /// The box mean is rounded to single precision before use, as in the reference.
    pub box_mean_single_precision: bool,

    /// "Standard" only: what a frame gets when every weight of its window underflows to zero.
    pub zero_weight_sum: ZeroWeightBehaviour,
}

impl Default for SmoothingOptions {
    fn default() -> Self {
        SmoothingOptions {
            base_period: 301,
            standard_sigma_degrees: 15.0,
            standard_uses_adapted_period: true,
            standard_half_window: None,
            stability_half_window: None,
            frame_rate_override: None,
            clamp_degrees: 90.0,
            box_mean_single_precision: true,
            zero_weight_sum: ZeroWeightBehaviour::NotANumber,
        }
    }
}

/// See [`SmoothingOptions::zero_weight_sum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ZeroWeightBehaviour {
    /// The literal value of the formula, default: the correction of that frame and axis is NaN (undefined).
    /// The application step and the trajectory file writer refuse such a trajectory.
    #[default]
    NotANumber = 0,

    /// Correction 0 for that frame and axis (the frame is left unstabilised on that axis).
    ZeroCorrection = 1,
}

/// The window numbers that result from [`SmoothingOptions`] for a frame rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmoothingWindow {
    pub period: i32,
    pub window: i32,
    pub half_window: i32,
    pub reference_half_window: i32,
}

impl SmoothingWindow {
    /// Frames actually averaged: 2 * half_window + 1.
    pub fn frames(&self) -> i32 {
        2 * self.half_window + 1
    }
}

/// Path -> correction, both filters of note 05 section 5.3, with the windows of 5.2.
/// correction = smoothed path - path, each component clamped to +/-90 degrees.
const DEG: f64 = PI / 180.0;
const PER_BASE_RATE: f64 = 1.0 / 29.97; // the reference's constant 0.0333667 (note 05, 5.2)

/// The window for a strength at a frame rate (note 05, table in 5.2). `None` = default options.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn window(
    strength: CorrectionStrength,
    fps: f64,
    options: Option<&SmoothingOptions>,
) -> Result<SmoothingWindow, StabilizerError> {
    let defaults = SmoothingOptions::default();
    let options = options.unwrap_or(&defaults);
    if !(fps > 0.0) {
        return out_of_range(
            "Specified argument was out of the range of valid values. (Parameter 'fps')",
        );
    }

    let filter_fps = options.frame_rate_override.unwrap_or(fps);
    let mut period = options.base_period;
    if strength == CorrectionStrength::Standard && options.standard_uses_adapted_period {
        // 4.4a: period = round((period div 2) * 2 * r) + 1, r = round(fps) / 29.97.
        let r = AdaptedParameters::round(filter_fps) * PER_BASE_RATE;
        period = AdaptedParameters::round((period / 2 * 2) as f64 * r) as i32 + 1;
    }

    let window = AdaptedParameters::round(period as f64 * filter_fps * PER_BASE_RATE) as i32;
    let mut half = window / 2;
    let overridden = if strength == CorrectionStrength::Standard {
        options.standard_half_window
    } else {
        options.stability_half_window
    };
    if let Some(h) = overridden {
        if h < 0 {
            return out_of_range("A half-window cannot be negative. (Parameter 'options')");
        }

        half = h;
    }

    // W0 = min(round(2 * fps), P); h0 = W0 div 2.
    let w0 = (AdaptedParameters::round(2.0 * filter_fps) as i32).min(period);
    Ok(SmoothingWindow {
        period,
        window,
        half_window: half,
        reference_half_window: w0 / 2,
    })
}

/// Returns a trajectory with the same path and the correction for `strength`. `None` = default options.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn smooth(
    trajectory: &Trajectory,
    strength: CorrectionStrength,
    options: Option<&SmoothingOptions>,
) -> Result<Trajectory, StabilizerError> {
    let defaults = SmoothingOptions::default();
    let options = options.unwrap_or(&defaults);
    if !(options.clamp_degrees > 0.0) || options.base_period <= 0 {
        return out_of_range("ClampDegrees and BasePeriod must be positive. (Parameter 'options')");
    }

    // The path is finite: the Trajectory constructor refuses NaN and infinite path values, so a
    // bad sample can not be averaged away silently here.
    let n = trajectory.frame_count();
    if strength == CorrectionStrength::None {
        return trajectory.with_correction(
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            CorrectionStrength::None,
        );
    }

    let window = window(strength, trajectory.fps(), Some(options))?;
    let (mut pan, mut tilt, mut roll) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    if strength == CorrectionStrength::PrioritizeStability {
        box_filter(
            trajectory.path_pan(),
            &mut pan,
            window.half_window,
            options.clamp_degrees,
            options.box_mean_single_precision,
        );
        box_filter(
            trajectory.path_tilt(),
            &mut tilt,
            window.half_window,
            options.clamp_degrees,
            options.box_mean_single_precision,
        );
        box_filter(
            trajectory.path_roll(),
            &mut roll,
            window.half_window,
            options.clamp_degrees,
            options.box_mean_single_precision,
        );
    } else {
        angle_gaussian(trajectory.path_pan(), &mut pan, window, options)?;
        angle_gaussian(trajectory.path_tilt(), &mut tilt, window, options)?;
        box_filter(
            trajectory.path_roll(),
            &mut roll,
            window.half_window,
            options.clamp_degrees,
            false,
        );
    }

    trajectory.with_correction(pan, tilt, roll, strength)
}

/// Filter mode 0: mean over i-h..i+h with edge replication; works in radians like the reference.
fn box_filter(
    path_degrees: &[f64],
    correction_degrees: &mut [f64],
    h: i32,
    clamp_degrees: f64,
    single_precision: bool,
) {
    let n = path_degrees.len();
    if n == 0 {
        return;
    }

    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + path_degrees[i] * DEG;
    }

    let (first, last) = (path_degrees[0] * DEG, path_degrees[n - 1] * DEG);
    let clamp = clamp_degrees * DEG;
    let count_all = 2.0 * h as f64 + 1.0;
    let top = n as i64 - 1;
    for i in 0..n {
        let (lo, hi) = (i as i64 - h as i64, i as i64 + h as i64);
        let below = if lo < 0 { -lo } else { 0 };
        let above = if hi > top { hi - top } else { 0 };
        let (a, b) = (lo.max(0) as usize, hi.min(top) as usize);
        let mut mean =
            (prefix[b + 1] - prefix[a] + below as f64 * first + above as f64 * last) / count_all;
        if single_precision {
            mean = mean as f32 as f64;
        }

        correction_degrees[i] = clamp_f64(mean - path_degrees[i] * DEG, -clamp, clamp) / DEG;
    }
}

/// Filter mode 1 for pan or tilt: weights exp(-k (p_j - r_i)^2) around the edge-replicated local mean
/// r_i over i-h0..i+h0, k = (180/pi)^2 / (2 sigma^2) per rad^2.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn angle_gaussian(
    path_degrees: &[f64],
    correction_degrees: &mut [f64],
    window: SmoothingWindow,
    options: &SmoothingOptions,
) -> Result<(), StabilizerError> {
    let n = path_degrees.len();
    if n == 0 {
        return Ok(());
    }

    if !(options.standard_sigma_degrees > 0.0) {
        return out_of_range("StandardSigmaDegrees must be positive. (Parameter 'options')");
    }

    let k = (180.0 / PI) * (180.0 / PI)
        / (2.0 * options.standard_sigma_degrees * options.standard_sigma_degrees);
    let clamp = options.clamp_degrees * DEG;
    let (h, h0) = (
        window.half_window as i64,
        window.reference_half_window as i64,
    );
    let p: Vec<f64> = path_degrees.iter().map(|v| v * DEG).collect();
    let top = n as i64 - 1;
    for i in 0..n {
        let mut reference = 0.0;
        for j in i as i64 - h0..=i as i64 + h0 {
            reference += p[j.clamp(0, top) as usize];
        }

        reference /= 2.0 * h0 as f64 + 1.0;

        let (mut weighted, mut weights) = (0.0, 0.0);
        for j in i as i64 - h..=i as i64 + h {
            let v = p[j.clamp(0, top) as usize];
            let d = v - reference;
            let w = cmath::exp(-k * d * d);
            weighted += w * v;
            weights += w;
        }

        if !(weights > 0.0) {
            // 0 / 0 in the note's formula (every weight underflowed).
            correction_degrees[i] =
                if options.zero_weight_sum == ZeroWeightBehaviour::ZeroCorrection {
                    0.0
                } else {
                    f64::NAN
                };
            continue;
        }

        correction_degrees[i] = clamp_f64(weighted / weights - p[i], -clamp, clamp) / DEG;
    }

    Ok(())
}
