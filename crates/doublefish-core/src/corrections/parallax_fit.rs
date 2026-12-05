//! Port of src/DoubleFish.Core/Corrections/ParallaxFit.cs.

use super::{throw_if_cancellation_requested, Result};
use crate::api::{FactoryEyeModel, FactoryLensModel, SourcePixel, ViewerEye};
use crate::calibration::factory_eye_rotation;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

/// A point of the right eye, the epipolar row its partner has in the left eye, and the match quality.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ParallaxObservation {
    pub(crate) right_source_point: SourcePixel,
    pub(crate) left_row_degrees: f64,
    pub(crate) quality: f64,
}

impl ParallaxObservation {
    pub(crate) const fn new(right_source_point: SourcePixel, left_row_degrees: f64, quality: f64) -> ParallaxObservation {
        ParallaxObservation { right_source_point, left_row_degrees, quality }
    }
}

const PARAMETER_COUNT: usize = 4;
const ROBUST_ERROR_DEGREES: f64 = 0.2;
const GEOMETRY_PRIOR_WEIGHT: f64 = 0.06;
const DERIVATIVE_STEPS: [f64; PARAMETER_COUNT] = [0.1, 0.1, 0.01, 0.01];

type Parameters = [f64; PARAMETER_COUNT];
type Equations = [[f64; PARAMETER_COUNT + 1]; PARAMETER_COUNT];

/// `ParallaxFit.Estimate`: `None` when the features cannot constrain the four geometry changes.
pub(crate) fn estimate(
    factory: &FactoryLensModel,
    pairs: &[ParallaxObservation],
    cancellation_token: &CancellationToken,
) -> Result<Option<FactoryLensModel>> {
    let matrix = factory_eye_rotation::to_matrix(&factory.right_eye);
    let pan = angles::to_degrees(cmath::atan2(matrix.get(2, 0), matrix.get(2, 2)));
    let tilt = angles::to_degrees(cmath::asin(dotnet_math::clamp(-matrix.get(2, 1), -1.0, 1.0)));
    let roll = angles::to_degrees(cmath::atan2(-matrix.get(0, 1), matrix.get(1, 1)));
    let mut parameters: Parameters = [0.0, 0.0, pan, tilt];
    let original: Parameters = parameters;
    let pixel_limit = f64::from(factory.frame_width_pixels) / factory.sensor_width_millimetres;
    let lower: Parameters = [-pixel_limit, -pixel_limit, pan - 4.0, tilt - 4.0];
    let upper: Parameters = [pixel_limit, pixel_limit, pan + 4.0, tilt + 4.0];
    let step_limit: Parameters = [5.0, 5.0, 2.0, 2.0];
    let prior_units: Parameters = [pixel_limit / 4.0, pixel_limit / 4.0, 1.25, 1.25];
    let mut slopes: Parameters = [0.0; PARAMETER_COUNT];
    for _ in 0..16 {
        throw_if_cancellation_requested(cancellation_token)?;
        let current = apply(factory, &parameters, roll);
        let mut trial_models: Vec<FactoryLensModel> = Vec::with_capacity(PARAMETER_COUNT);
        for axis in 0..PARAMETER_COUNT {
            let previous = parameters[axis];
            parameters[axis] += DERIVATIVE_STEPS[axis];
            trial_models.push(apply(factory, &parameters, roll));
            parameters[axis] = previous;
        }

        let mut equations: Equations = [[0.0; PARAMETER_COUNT + 1]; PARAMETER_COUNT];
        for pair in pairs {
            let error = residual(&current, pair);
            if error.abs() > 15.0 {
                continue;
            }

            let weight = pair.quality
                * pair.quality
                * dotnet_math::min(1.0, ROBUST_ERROR_DEGREES / dotnet_math::max(error.abs(), 1e-6)).sqrt();
            for axis in 0..PARAMETER_COUNT {
                slopes[axis] = weight * (residual(&trial_models[axis], pair) - error) / DERIVATIVE_STEPS[axis];
            }

            for row in 0..PARAMETER_COUNT {
                for column in 0..PARAMETER_COUNT {
                    equations[row][column] += slopes[row] * slopes[column];
                }

                equations[row][PARAMETER_COUNT] -= slopes[row] * weight * error;
            }
        }

        // Epipolar rows often constrain several combinations of centre
        // and angle similarly. Prefer the factory geometry where the
        // frame does not provide evidence to move farther from it.
        for axis in 0..PARAMETER_COUNT {
            let weight = GEOMETRY_PRIOR_WEIGHT / (prior_units[axis] * prior_units[axis]);
            equations[axis][axis] += weight;
            equations[axis][PARAMETER_COUNT] -= weight * (parameters[axis] - original[axis]);
        }

        let Some(change) = try_solve(&mut equations) else {
            return Ok(None);
        };

        let mut factor = 1.0_f64;
        for axis in 0..PARAMETER_COUNT {
            factor = dotnet_math::min(factor, step_limit[axis] / dotnet_math::max(change[axis].abs(), 1e-6));
        }

        // The centre and angles can partly compensate for each other.
        // Shrink the whole step together and take it only if the robust
        // objective decreases, so that a loosely constrained fit cannot oscillate.
        let current_loss = loss(&current, pairs) + prior_loss(&parameters, &original, &prior_units);
        let mut accepted = false;
        let mut trial: Parameters = [0.0; PARAMETER_COUNT];
        for _ in 0..8 {
            let mut max_change = 0.0_f64;
            for axis in 0..PARAMETER_COUNT {
                trial[axis] = dotnet_math::clamp(parameters[axis] + factor * change[axis], lower[axis], upper[axis]);
                max_change = dotnet_math::max(max_change, (trial[axis] - parameters[axis]).abs());
            }

            if max_change < 1e-4 {
                break;
            }

            if loss(&apply(factory, &trial, roll), pairs) + prior_loss(&trial, &original, &prior_units) < current_loss {
                parameters = trial;
                accepted = true;
                break;
            }

            factor /= 2.0;
        }

        if !accepted {
            break;
        }
    }

    Ok(Some(apply(factory, &parameters, roll)))
}

/// `ParallaxFit.Residual`: the row of the point in the right eye less the row in the left eye, in degrees.
pub(crate) fn residual(lens: &FactoryLensModel, pair: &ParallaxObservation) -> f64 {
    let Some((longitude, latitude)) =
        lens.try_unproject_from_source(ViewerEye::Right, pair.right_source_point.x_pixels, pair.right_source_point.y_pixels)
    else {
        return 180.0;
    };

    let right = ViewDirection::from_longitude_latitude(longitude, latitude);
    let right_row = angles::to_degrees(cmath::atan2(right.up, right.forward));
    right_row - pair.left_row_degrees
}

fn loss(lens: &FactoryLensModel, pairs: &[ParallaxObservation]) -> f64 {
    let mut total = 0.0_f64;
    for pair in pairs {
        let error = residual(lens, pair).abs();
        let loss = if error < ROBUST_ERROR_DEGREES {
            0.5 * error * error
        } else {
            ROBUST_ERROR_DEGREES * (error - 0.5 * ROBUST_ERROR_DEGREES)
        };
        let quality = pair.quality * pair.quality;
        total += quality * quality * loss;
    }

    total
}

fn prior_loss(parameters: &Parameters, original: &Parameters, units: &Parameters) -> f64 {
    let mut total = 0.0_f64;
    for axis in 0..PARAMETER_COUNT {
        let difference = (parameters[axis] - original[axis]) / units[axis];
        total += 0.5 * GEOMETRY_PRIOR_WEIGHT * difference * difference;
    }

    total
}

fn apply(factory: &FactoryLensModel, parameters: &Parameters, roll: f64) -> FactoryLensModel {
    let rotation =
        factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(parameters[2], parameters[3], roll));
    FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + parameters[0],
            center_y_pixels: factory.right_eye.center_y_pixels + parameters[1],
            yaw_degrees: rotation.yaw_degrees,
            pitch_degrees: rotation.pitch_degrees,
            roll_degrees: rotation.roll_degrees,
            ..factory.right_eye
        },
        ..factory.clone()
    }
}

// Partial pivoting rejects a fit when the available features cannot
// independently constrain the four geometry changes.
fn try_solve(equations: &mut Equations) -> Option<Parameters> {
    let mut solution: Parameters = [0.0; PARAMETER_COUNT];
    for column in 0..PARAMETER_COUNT {
        let mut pivot = column;
        for row in column + 1..PARAMETER_COUNT {
            if equations[row][column].abs() > equations[pivot][column].abs() {
                pivot = row;
            }
        }

        if equations[pivot][column].abs() < 1e-8 {
            return None;
        }

        for index in column..=PARAMETER_COUNT {
            let held = equations[column][index];
            equations[column][index] = equations[pivot][index];
            equations[pivot][index] = held;
        }

        for row in column + 1..PARAMETER_COUNT {
            let ratio = equations[row][column] / equations[column][column];
            for index in column..=PARAMETER_COUNT {
                equations[row][index] -= ratio * equations[column][index];
            }
        }
    }

    for row in (0..PARAMETER_COUNT).rev() {
        let mut remaining = equations[row][PARAMETER_COUNT];
        for column in row + 1..PARAMETER_COUNT {
            remaining -= equations[row][column] * solution[column];
        }

        solution[row] = remaining / equations[row][row];
    }

    Some(solution)
}
