//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/StabilizationApplication.cs.

use std::f64::consts::PI;

use crate::conventions::StabilizerConventions;
use crate::dotnet::max_f64;
use crate::error::{argument, StabilizerError};
use crate::mat3::Mat3;
use crate::trajectory::Trajectory;

/// What the remap needs for one source frame (note 06 sections 1.1, 3.2, 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameCorrection {
    pub is_lambda_millidegrees: f64,
    pub is_psi_millidegrees: f64,
    pub is_roll_millidegrees: f64,
    pub mask_pan_millidegrees: f64,
    pub mask_tilt_millidegrees: f64,
    pub mask_roll_millidegrees: f64,
    pub s: Mat3,
    pub mk: Mat3,
}

impl FrameCorrection {
    /// No stabilisation: S = Mk = identity (note 06, 1.1 last bullet).
    pub const IDENTITY: FrameCorrection = FrameCorrection {
        is_lambda_millidegrees: 0.0,
        is_psi_millidegrees: 0.0,
        is_roll_millidegrees: 0.0,
        mask_pan_millidegrees: 0.0,
        mask_tilt_millidegrees: 0.0,
        mask_roll_millidegrees: 0.0,
        s: Mat3::IDENTITY,
        mk: Mat3::IDENTITY,
    };
}

/// All frames of a clip, ready for the remap.
#[derive(Clone, Debug, PartialEq)]
pub struct AppliedStabilization {
    /// Index = 0-based SOURCE frame (note 06, 1.2; whether the reference counts from the in-point is OPEN, item 7a).
    pub frames: Vec<FrameCorrection>,

    /// max over frames of 2 * sqrt((lambda - mask_pan)^2 + (psi - mask_tilt)^2) (note 06, 3.3). The reference
    /// computes it and, as far as the note could see, drops it; reported for completeness only.
    pub maximum_deviation_millidegrees: f64,
}

impl AppliedStabilization {
    /// The correction for a source frame; identity outside the analysed range (note 06, section 8 item 5).
    pub fn for_source_frame(&self, source_frame: i64) -> FrameCorrection {
        if source_frame >= 0 && source_frame < self.frames.len() as i64 {
            self.frames[source_frame as usize]
        } else {
            FrameCorrection::IDENTITY
        }
    }
}

/// Turns a trajectory into the per-frame matrices of note 06:
/// picture `d = E * Q * Mn * S * v` with `S = Rz(is_roll) * Rx(is_psi) * Ry(is_lambda)`, the same S for
/// both eyes and the RIGHT-MOST factor of the note-03 chain (it acts first on the output ray);
/// mask `dm = E * Q * Mn * Mk * v` with `Mk = Rz(mask_roll) * Rx(mask_tilt) * Ry(mask_pan)`, the mask
/// triple being the centred 49-frame box mean of (is_lambda, is_psi, -is_roll), always divided by 49.
/// Half width of the mask average: frames i-24..i+24 (note 06, 3.2).
pub const MASK_HALF_WINDOW: usize = 24;

const MILLI_DEG: f64 = PI / 180.0 / 1000.0;

/// `None` = the default conventions.
pub fn build(
    trajectory: &Trajectory,
    conventions: Option<&StabilizerConventions>,
) -> Result<AppliedStabilization, StabilizerError> {
    let conventions = conventions.unwrap_or(&StabilizerConventions::DEFAULT);
    conventions.validate()?;
    let n = trajectory.frame_count();
    let undefined = trajectory.first_undefined_correction();
    if undefined >= 0 {
        return argument(format!(
                "The correction of frame {undefined} is undefined (NaN); see SmoothingOptions.ZeroWeightSum. (Parameter 'trajectory')"
            ));
    }

    let (to_is, to_mask) = (conventions.correction_to_is, conventions.is_to_mask);

    let lambda: Vec<f64> = trajectory
        .correction_pan()
        .iter()
        .map(|v| v * 1000.0 * to_is.pan)
        .collect();
    let psi: Vec<f64> = trajectory
        .correction_tilt()
        .iter()
        .map(|v| v * 1000.0 * to_is.tilt)
        .collect();
    let roll: Vec<f64> = trajectory
        .correction_roll()
        .iter()
        .map(|v| v * 1000.0 * to_is.roll)
        .collect();

    let mask_input_pan = to_mask_millidegrees(&lambda, to_mask.pan);
    let mask_input_tilt = to_mask_millidegrees(&psi, to_mask.tilt);
    let mask_input_roll = to_mask_millidegrees(&roll, to_mask.roll);
    let (mask_pan, mask_tilt, mask_roll) = (
        mask_mean(&mask_input_pan),
        mask_mean(&mask_input_tilt),
        mask_mean(&mask_input_roll),
    );
    let mut frames = Vec::with_capacity(n);
    let mut maximum_deviation = 0.0;
    for i in 0..n {
        let s = Mat3::from_roll_psi_lambda(
            roll[i] * MILLI_DEG,
            psi[i] * MILLI_DEG,
            lambda[i] * MILLI_DEG,
        );
        let mk = Mat3::from_roll_psi_lambda(
            mask_roll[i] * MILLI_DEG,
            mask_tilt[i] * MILLI_DEG,
            mask_pan[i] * MILLI_DEG,
        );
        frames.push(FrameCorrection {
            is_lambda_millidegrees: lambda[i],
            is_psi_millidegrees: psi[i],
            is_roll_millidegrees: roll[i],
            mask_pan_millidegrees: mask_pan[i],
            mask_tilt_millidegrees: mask_tilt[i],
            mask_roll_millidegrees: mask_roll[i],
            s,
            mk,
        });
        let (da, db) = (
            mask_input_pan[i] - mask_pan[i],
            mask_input_tilt[i] - mask_tilt[i],
        );
        maximum_deviation = max_f64(maximum_deviation, 2.0 * (da * da + db * db).sqrt());
    }

    Ok(AppliedStabilization {
        frames,
        maximum_deviation_millidegrees: maximum_deviation,
    })
}

/// S for one stored correction triple in degrees: `S = Rz(-d2) * Rx(d1) * Ry(d0)` with the default
/// conventions (note 06, 2.2).
pub fn correction_matrix(
    correction_pan_degrees: f64,
    correction_tilt_degrees: f64,
    correction_roll_degrees: f64,
    conventions: Option<&StabilizerConventions>,
) -> Mat3 {
    let s = conventions
        .unwrap_or(&StabilizerConventions::DEFAULT)
        .correction_to_is;
    const DEG: f64 = PI / 180.0;
    Mat3::from_roll_psi_lambda(
        s.roll * correction_roll_degrees * DEG,
        s.tilt * correction_tilt_degrees * DEG,
        s.pan * correction_pan_degrees * DEG,
    )
}

fn to_mask_millidegrees(values: &[f64], sign: f64) -> Vec<f64> {
    // Canon converts the stored is angles back to degrees before scaling all three mask axes by +1000.
    let input_scale = 1000.0 * sign;
    values.iter().map(|v| (v / input_scale) * 1000.0).collect()
}

fn mask_mean(values: &[f64]) -> Vec<f64> {
    let mut mean = vec![0.0; values.len()];
    for (i, out) in mean.iter_mut().enumerate() {
        let first = i.saturating_sub(MASK_HALF_WINDOW);
        let last = (values.len() - 1).min(i + MASK_HALF_WINDOW);
        let mut sum = 0.0;
        for value in &values[first..=last] {
            sum += value;
        }

        *out = sum / (2 * MASK_HALF_WINDOW + 1) as f64; // The omitted edge samples are zero.
    }

    mean
}
