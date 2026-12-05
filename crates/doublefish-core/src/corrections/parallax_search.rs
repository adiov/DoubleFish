//! Port of src/DoubleFish.Core/Corrections/ParallaxSearch.cs.
//!
//! Search and quality checks for the dual-fisheye lens configuration in note 04.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::parallax_reprojection::{EyeAdjustment, ParallaxPair, ParallaxReprojection, PreparedPair};
use super::{parallel, throw_if_cancellation_requested, Result};
use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel};
use crate::calibration::{factory_eye_rotation, factory_lens_defaults};
use crate::projection::view_direction::angles;
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

/// A candidate of the search: centre offsets in units of 1/8192 of the frame width and angles in
/// steps of 0.05 degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ParallaxCandidate {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) pan: i32,
    pub(crate) tilt: i32,
}

impl ParallaxCandidate {
    pub(crate) const fn new(x: i32, y: i32, pan: i32, tilt: i32) -> ParallaxCandidate {
        ParallaxCandidate { x, y, pan, tilt }
    }

    pub(crate) fn offset_by(&self, x: i32, y: i32, pan: i32, tilt: i32) -> ParallaxCandidate {
        ParallaxCandidate::new(self.x + x, self.y + y, self.pan + pan, self.tilt + tilt)
    }

    pub(crate) fn distance_squared(&self, other: &ParallaxCandidate) -> i32 {
        square(self.x - other.x) + square(self.y - other.y) + square(self.pan - other.pan) + square(self.tilt - other.tilt)
    }

    pub(crate) fn is_later_in_native_serial_order(&self, other: &ParallaxCandidate) -> bool {
        (self.pan, self.tilt, self.y, self.x) > (other.pan, other.tilt, other.y, other.x)
    }
}

fn square(value: i32) -> i32 {
    value * value
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StereoParallaxFit {
    pub(crate) lens_model: FactoryLensModel,
    pub(crate) candidate: ParallaxCandidate,
    pub(crate) feature_count: i32,
    pub(crate) detection_ratio: f64,
    pub(crate) score: f64,
    pub(crate) error16: f64,
    pub(crate) passed_gate: bool,
    pub(crate) before_degrees: f64,
    pub(crate) after_degrees: f64,
}

const MAXIMUM_ERROR_BIN: i32 = 4096;
const ANGLE_STEP: f64 = 0.05;
const MAXIMUM_OFFSET_UNITS: i32 = 141;
// The configured 4.01 degree limit admits at most 80 increments of 0.05 degrees.
const MAXIMUM_ANGLE_UNITS: i32 = 80;

fn wide_weights() -> &'static [f32] {
    static WEIGHTS: OnceLock<Vec<f32>> = OnceLock::new();
    WEIGHTS.get_or_init(|| weights(16.0))
}

fn medium_weights() -> &'static [f32] {
    static WEIGHTS: OnceLock<Vec<f32>> = OnceLock::new();
    WEIGHTS.get_or_init(|| weights(8.0))
}

fn narrow_weights() -> &'static [f32] {
    static WEIGHTS: OnceLock<Vec<f32>> = OnceLock::new();
    WEIGHTS.get_or_init(|| weights(4.0))
}

pub(crate) fn supports(factory: &FactoryLensModel) -> bool {
    factory_lens_defaults::find_by_lens_name(Some(&factory.lens_name)).is_some_and(|design| {
        (design == factory_lens_defaults::rf_52mm_dual_fisheye() || design == factory_lens_defaults::rf_s_39mm_dual_fisheye())
            && factory.left_eye_is_right_half_of_frame
            && factory.right_design_centre_nanometres.is_some()
            && factory.baseline_millimetres.is_finite()
            && factory.baseline_millimetres > 0.0
    })
}

pub(crate) fn uses_native_serial_tie_order(factory: &FactoryLensModel) -> bool {
    factory.source == CalibrationSource::ClipMetadata
        && factory.is_eos_r5c
        && factory_lens_defaults::find_by_lens_name(Some(&factory.lens_name)) == Some(factory_lens_defaults::rf_52mm_dual_fisheye())
        && supports(factory)
}

/// `ParallaxSearch.Estimate`.
pub(crate) fn estimate(
    factory: &FactoryLensModel,
    features: &[ParallaxPair],
    cell_count: i32,
    force: bool,
    cancellation_token: &CancellationToken,
) -> Result<Option<StereoParallaxFit>> {
    throw_if_cancellation_requested(cancellation_token)?;
    if cell_count <= 0 || !supports(factory) {
        return Ok(None);
    }

    let ranked: Vec<ParallaxPair> = features.iter().copied().filter(|feature| (0..=1).contains(&feature.rank)).collect();
    let detection_ratio = ranked.len() as f64 / (2.0 * f64::from(cell_count));
    if ranked.is_empty() || (!force && detection_ratio < 0.4) {
        return Ok(None);
    }

    let reprojection = ParallaxReprojection::new(factory);
    let pairs = reprojection.prepare(&ranked);
    if pairs.is_empty() {
        return Ok(None);
    }

    let unit = f64::from(factory.frame_width_pixels) / 8192.0;
    let initial = factory_eye_rotation::to_matrix(&factory.right_eye);
    let pan = angles::to_degrees(cmath::atan2(initial.get(2, 0), initial.get(2, 2)));
    let tilt = angles::to_degrees(cmath::asin(dotnet_math::clamp(-initial.get(2, 1), -1.0, 1.0)));
    let roll = angles::to_degrees(cmath::atan2(-initial.get(0, 1), initial.get(1, 1)));

    let adjustment = |candidate: &ParallaxCandidate| -> EyeAdjustment {
        let rotation = factory_eye_rotation::from_camera_angles(
            pan + f64::from(candidate.pan) * ANGLE_STEP,
            tilt + f64::from(candidate.tilt) * ANGLE_STEP,
            roll,
        );
        // `-candidate.Y * unit`: the whole number is negated, so a zero stays a positive zero.
        EyeAdjustment::new(f64::from(candidate.x) * unit, f64::from(-candidate.y) * unit, rotation, rotation.inverse())
    };

    let native_serial_ties = uses_native_serial_tie_order(factory);
    let search = |origin: ParallaxCandidate,
                  candidates: Vec<ParallaxCandidate>,
                  matches: &[PreparedPair],
                  weights: &[f32]|
     -> Result<ParallaxCandidate> {
        if matches.is_empty() {
            return Ok(origin);
        }

        // generate_candidates groups rotations by centre. The offsets-only search
        // visits each centre once and needs no cached rays.
        let mut rays_by_center = HashMap::new();
        for rotations in candidates.chunk_by(|a, b| (a.x, a.y) == (b.x, b.y)) {
            if rotations.len() > 1 {
                throw_if_cancellation_requested(cancellation_token)?;
                let first = &rotations[0];
                rays_by_center.insert((first.x, first.y), reprojection.prepare_right_rays(matches, &adjustment(first)));
            }
        }

        let scores = parallel::map_range(0, candidates.len() as i32, cancellation_token, |index| {
            let candidate = &candidates[index as usize];
            let adjustment = adjustment(candidate);
            let score = if let Some(rays) = rays_by_center.get(&(candidate.x, candidate.y)) {
                weighted_score(rays.iter().map(|&(pair, ray)| reprojection.error_squared_from_lens_ray(pair, ray, &adjustment, false)), weights)
            } else {
                weighted_score(matches.iter().map(|pair| reprojection.error_squared(pair, &adjustment, false)), weights)
            };
            Ok(score)
        })?;

        let mut best_score = f64::NEG_INFINITY;
        let mut winner = origin;
        for (candidate, &candidate_score) in candidates.iter().zip(&scores) {
            // Serial Canon keeps the last equal-scoring candidate in pan, tilt, Y, X order.
            // Rank ties by that order so parallel evaluation has no effect on the winner.
            if candidate_score > best_score
                || (candidate_score == best_score
                    && (if native_serial_ties {
                        candidate.is_later_in_native_serial_order(&winner)
                    } else {
                        candidate.distance_squared(&origin) < winner.distance_squared(&origin)
                    }))
            {
                best_score = candidate_score;
                winner = *candidate;
            }
        }

        Ok(winner)
    };

    let seed = ParallaxCandidate::new(0, 0, 0, 0);
    let best_per_cell: Vec<PreparedPair> = pairs.iter().copied().filter(|pair| pair.pair.rank == 0).collect();
    let offsets = search(seed, generate_candidates(seed, 140, 2, 0, 1), &best_per_cell, wide_weights())?;
    let search_angles = search(offsets, generate_candidates(offsets, 0, 1, 80, 2), &pairs, medium_weights())?;
    let best = search(search_angles, generate_candidates(search_angles, 4, 1, 4, 1), &pairs, narrow_weights())?;
    let chosen = adjustment(&best);
    if !fits_reference_ranges(
        factory,
        &chosen,
        pan + f64::from(best.pan) * ANGLE_STEP,
        tilt + f64::from(best.tilt) * ANGLE_STEP,
    ) {
        return Ok(None);
    }

    let mut count4 = 0_i32;
    let mut count16 = 0_i32;
    let mut sum4 = 0.0_f64;
    let mut sum16 = 0.0_f64;
    for pair in &pairs {
        let error = reprojection.error_squared(pair, &chosen, false);
        if error < 256.0 {
            count16 += 1;
            sum16 += error;
        }

        if error < 16.0 {
            count4 += 1;
            sum4 += error;
        }
    }

    // The original's floating-point checks can pass with no finite
    // inliers. Such an estimate supplies no usable alignment.
    if count16 == 0 {
        return Ok(None);
    }

    let score = f64::from(count4) / (2.0 * f64::from(cell_count) * (sum4 / f64::from(count4)).sqrt());
    let error16 = (sum16 / f64::from(count16)).sqrt();
    let passed = !(score < 0.05) && error16 < 3.0;
    let corrected = factory_eye_rotation::to_contract_angles(&chosen.right_rotation);
    let lens = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + chosen.shift_x,
            center_y_pixels: factory.right_eye.center_y_pixels + chosen.shift_y,
            yaw_degrees: corrected.yaw_degrees,
            pitch_degrees: corrected.pitch_degrees,
            roll_degrees: corrected.roll_degrees,
            ..factory.right_eye
        },
        ..factory.clone()
    };
    let original = EyeAdjustment::new(0.0, 0.0, initial, initial.inverse());

    let median_epipolar = |matches: &[PreparedPair], adjustment: &EyeAdjustment| -> f64 {
        let mut values: Vec<f64> = matches
            .iter()
            .map(|pair| reprojection.epipolar_error_degrees(pair, adjustment))
            .filter(|value| value.is_finite())
            .collect();
        // `Array.Sort(double[])`; the values are finite.
        values.sort_by(f64::total_cmp);
        if values.is_empty() {
            f64::NAN
        } else {
            (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
        }
    };

    Ok(Some(StereoParallaxFit {
        lens_model: lens,
        candidate: best,
        feature_count: ranked.len() as i32,
        detection_ratio,
        score,
        error16,
        passed_gate: passed,
        before_degrees: median_epipolar(&pairs, &original),
        after_degrees: median_epipolar(&pairs, &chosen),
    }))
}

pub(crate) fn generate_candidates(
    origin: ParallaxCandidate,
    offset_range: i32,
    offset_step: i32,
    angle_range: i32,
    angle_step: i32,
) -> Vec<ParallaxCandidate> {
    let offsets = 2 * offset_range / offset_step + 1;
    let angles = 2 * angle_range / angle_step + 1;
    let mut candidates = Vec::with_capacity((offsets * offsets * angles * angles).max(0) as usize);
    let mut x = -offset_range;
    while x <= offset_range {
        let mut y = -offset_range;
        while y <= offset_range {
            let mut pan = -angle_range;
            while pan <= angle_range {
                let mut tilt = -angle_range;
                while tilt <= angle_range {
                    let candidate = origin.offset_by(x, y, pan, tilt);
                    if candidate.x.abs() <= MAXIMUM_OFFSET_UNITS
                        && candidate.y.abs() <= MAXIMUM_OFFSET_UNITS
                        && candidate.pan.abs() <= MAXIMUM_ANGLE_UNITS
                        && candidate.tilt.abs() <= MAXIMUM_ANGLE_UNITS
                    {
                        candidates.push(candidate);
                    }

                    tilt += angle_step;
                }

                pan += angle_step;
            }

            y += offset_step;
        }

        x += offset_step;
    }

    candidates
}

fn weights(sigma: f64) -> Vec<f32> {
    let denominator = 2.0 * sigma * sigma;
    (0..MAXIMUM_ERROR_BIN).map(|bin| cmath::exp(f64::from(-bin.max(1)) / denominator) as f32).collect()
}

fn weighted_score(errors: impl Iterator<Item = f64>, weights: &[f32]) -> f64 {
    let mut total = 0.0;
    for error in errors {
        if error < f64::from(MAXIMUM_ERROR_BIN) {
            total += f64::from(weights[error as i32 as usize]);
        }
    }
    total
}

fn fits_reference_ranges(factory: &FactoryLensModel, adjustment: &EyeAdjustment, pan: f64, tilt: f64) -> bool {
    let Some(design) = factory.right_design_centre_nanometres else {
        return false;
    };

    let sensor_width = factory.sensor_width_millimetres * 1_000_000.0;
    let sensor_height = factory.sensor_height_millimetres * 1_000_000.0;
    let pitch = sensor_width / f64::from(factory.frame_width_pixels);
    let x = (factory.right_eye.center_x_pixels + adjustment.shift_x) * pitch - sensor_width / 2.0 - f64::from(design.0);
    let y = sensor_height / 2.0 - f64::from(design.1) - (factory.right_eye.center_y_pixels + adjustment.shift_y) * pitch;
    x.abs() <= 1_000_000.0 && y.abs() <= 1_000_000.0 && pan.abs() <= 5.0 && tilt.abs() <= 5.0
}
