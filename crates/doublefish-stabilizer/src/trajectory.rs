//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Trajectory.cs.

use crate::conventions::AxisSigns;
use crate::dotnet::format_r;
use crate::error::{argument, out_of_range, StabilizerError};

/// "Correction Strength" of the reference (note 05, 2.2): sidecar value 2 = Standard, 1 = Prioritize Stability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CorrectionStrength {
    /// No correction computed yet (all corrections zero).
    #[default]
    None = 0,
    PrioritizeStability = 1,
    Standard = 2,
}

impl CorrectionStrength {
    pub fn from_i32(value: i32) -> Option<CorrectionStrength> {
        match value {
            0 => Some(CorrectionStrength::None),
            1 => Some(CorrectionStrength::PrioritizeStability),
            2 => Some(CorrectionStrength::Standard),
            _ => None,
        }
    }
}

/// Per-frame diagnostics of the analysis: a set of flags in one byte (C# `[Flags] enum FrameStatus : byte`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct FrameStatus(pub u8);

impl FrameStatus {
    pub const OK: FrameStatus = FrameStatus(0);

    /// Matching or solving failed (or the frame was missing): the frame's motion is zero (note 05, 4.4).
    pub const FAILED: FrameStatus = FrameStatus(1);

    /// The motion exceeds the fps-scaled warning threshold (note 05, 4.4 warning_*).
    pub const LARGE_MOTION: FrameStatus = FrameStatus(2);

    /// The path was re-anchored at this frame (note 05, 4.5a).
    pub const DRIFT_ANCHOR: FrameStatus = FrameStatus(4);

    /// The long-baseline match at this anchor failed (no usable frame, too few matches, or its solve was rejected).
    pub const DRIFT_FAILED: FrameStatus = FrameStatus(8);

    /// The frame-to-frame solve ended on the border of the searched range: the motion that is reported is the
    /// largest the search can return, the true motion is probably larger.
    pub const SATURATED: FrameStatus = FrameStatus(16);

    /// The matches of this frame (or of the drift anchor at this frame) fit no single rotation: less than half of
    /// the picture area agrees with the reported motion.
    pub const MIXED_MOTION: FrameStatus = FrameStatus(32);

    /// True when any flag of `flags` is set (`(status & flags) != 0`).
    pub fn has(self, flags: FrameStatus) -> bool {
        self.0 & flags.0 != 0
    }
}

impl std::ops::BitOr for FrameStatus {
    type Output = FrameStatus;

    fn bitor(self, rhs: FrameStatus) -> FrameStatus {
        FrameStatus(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for FrameStatus {
    fn bitor_assign(&mut self, rhs: FrameStatus) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for FrameStatus {
    type Output = FrameStatus;

    fn bitand(self, rhs: FrameStatus) -> FrameStatus {
        FrameStatus(self.0 & rhs.0)
    }
}

/// The six values per frame the reference keeps (note 05 section 6): correction (pan, tilt, roll) and
/// camera path (pan, tilt, roll), all in degrees, in the "file sense" (before the (1000, 1000, -1000)
/// scaling to millidegrees that the application step performs).
#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory {
    fps_numerator: i32,
    fps_denominator: i32,
    path_pan: Vec<f64>,
    path_tilt: Vec<f64>,
    path_roll: Vec<f64>,
    correction_pan: Vec<f64>,
    correction_tilt: Vec<f64>,
    correction_roll: Vec<f64>,
    strength: CorrectionStrength,
    status: Option<Vec<FrameStatus>>,
}

impl Trajectory {
    /// The C# constructor. `None` corrections are all zero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fps_numerator: i32,
        fps_denominator: i32,
        path_pan: Vec<f64>,
        path_tilt: Vec<f64>,
        path_roll: Vec<f64>,
        correction_pan: Option<Vec<f64>>,
        correction_tilt: Option<Vec<f64>>,
        correction_roll: Option<Vec<f64>>,
        strength: CorrectionStrength,
        status: Option<Vec<FrameStatus>>,
    ) -> Result<Trajectory, StabilizerError> {
        if fps_numerator <= 0 || fps_denominator <= 0 {
            return out_of_range("The frame rate must be positive. (Parameter 'fpsNumerator')");
        }

        let n = path_pan.len();
        let correction_pan = correction_pan.unwrap_or_else(|| vec![0.0; n]);
        let correction_tilt = correction_tilt.unwrap_or_else(|| vec![0.0; n]);
        let correction_roll = correction_roll.unwrap_or_else(|| vec![0.0; n]);
        if path_tilt.len() != n
            || path_roll.len() != n
            || correction_pan.len() != n
            || correction_tilt.len() != n
            || correction_roll.len() != n
            || status.as_ref().is_some_and(|s| s.len() != n)
        {
            return argument("All per-frame arrays must have the same length.");
        }

        // A path value that is not a finite number would silently spoil every correction computed from it.
        require_finite(&path_pan, "pathPan", false)?;
        require_finite(&path_tilt, "pathTilt", false)?;
        require_finite(&path_roll, "pathRoll", false)?;
        require_finite(&correction_pan, "correctionPan", true)?;
        require_finite(&correction_tilt, "correctionTilt", true)?;
        require_finite(&correction_roll, "correctionRoll", true)?;

        Ok(Trajectory {
            fps_numerator,
            fps_denominator,
            path_pan,
            path_tilt,
            path_roll,
            correction_pan,
            correction_tilt,
            correction_roll,
            strength,
            status,
        })
    }

    /// A trajectory with a path only: corrections zero, strength None, no status.
    pub fn from_path(
        fps_numerator: i32,
        fps_denominator: i32,
        path_pan: Vec<f64>,
        path_tilt: Vec<f64>,
        path_roll: Vec<f64>,
    ) -> Result<Trajectory, StabilizerError> {
        Trajectory::new(
            fps_numerator,
            fps_denominator,
            path_pan,
            path_tilt,
            path_roll,
            None,
            None,
            None,
            CorrectionStrength::None,
            None,
        )
    }

    /// Index of the first frame whose correction is undefined (NaN), or -1. A correction can only be
    /// NaN where "Standard" smoothing met a zero weight sum.
    pub fn first_undefined_correction(&self) -> i32 {
        for i in 0..self.correction_pan.len() {
            if self.correction_pan[i].is_nan()
                || self.correction_tilt[i].is_nan()
                || self.correction_roll[i].is_nan()
            {
                return i as i32;
            }
        }

        -1
    }

    pub fn frame_count(&self) -> usize {
        self.path_pan.len()
    }

    pub fn fps_numerator(&self) -> i32 {
        self.fps_numerator
    }

    pub fn fps_denominator(&self) -> i32 {
        self.fps_denominator
    }

    pub fn fps(&self) -> f64 {
        self.fps_numerator as f64 / self.fps_denominator as f64
    }

    /// Camera path, degrees; frame 0 is (0, 0, 0) for an analysed clip. Always finite (checked by the constructor).
    pub fn path_pan(&self) -> &[f64] {
        &self.path_pan
    }

    pub fn path_tilt(&self) -> &[f64] {
        &self.path_tilt
    }

    pub fn path_roll(&self) -> &[f64] {
        &self.path_roll
    }

    /// Correction = smoothed path - path, degrees, clamped to +/-90.
    pub fn correction_pan(&self) -> &[f64] {
        &self.correction_pan
    }

    pub fn correction_tilt(&self) -> &[f64] {
        &self.correction_tilt
    }

    pub fn correction_roll(&self) -> &[f64] {
        &self.correction_roll
    }

    /// Which smoothing produced the corrections.
    pub fn strength(&self) -> CorrectionStrength {
        self.strength
    }

    /// Optional per-frame analysis status.
    pub fn status(&self) -> Option<&[FrameStatus]> {
        self.status.as_deref()
    }

    pub fn with_correction(
        &self,
        pan: Vec<f64>,
        tilt: Vec<f64>,
        roll: Vec<f64>,
        strength: CorrectionStrength,
    ) -> Result<Trajectory, StabilizerError> {
        Trajectory::new(
            self.fps_numerator,
            self.fps_denominator,
            self.path_pan.clone(),
            self.path_tilt.clone(),
            self.path_roll.clone(),
            Some(pan),
            Some(tilt),
            Some(roll),
            strength,
            self.status.clone(),
        )
    }

    /// Flips the sign of path AND correction per axis: what a different `path_axis` convention would have
    /// produced, without re-analysing. (Exact for the box filter; for "Standard" re-run the smoothing afterwards.)
    pub fn with_path_signs(&self, signs: AxisSigns) -> Result<Trajectory, StabilizerError> {
        signs.validate("signs")?;
        let scale = |v: &[f64], s: f64| -> Vec<f64> {
            if s == 1.0 {
                v.to_vec()
            } else {
                v.iter().map(|x| -x).collect()
            }
        };
        Trajectory::new(
            self.fps_numerator,
            self.fps_denominator,
            scale(&self.path_pan, signs.pan),
            scale(&self.path_tilt, signs.tilt),
            scale(&self.path_roll, signs.roll),
            Some(scale(&self.correction_pan, signs.pan)),
            Some(scale(&self.correction_tilt, signs.tilt)),
            Some(scale(&self.correction_roll, signs.roll)),
            self.strength,
            self.status.clone(),
        )
    }

    /// Rounds all six values to single precision, which is what the reference's cache carries
    /// (note 05, 4.1 step 6: the result passes through a float32 text scan).
    pub fn to_single_precision(&self) -> Result<Trajectory, StabilizerError> {
        let round = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| *x as f32 as f64).collect() };
        Trajectory::new(
            self.fps_numerator,
            self.fps_denominator,
            round(&self.path_pan),
            round(&self.path_tilt),
            round(&self.path_roll),
            Some(round(&self.correction_pan)),
            Some(round(&self.correction_tilt)),
            Some(round(&self.correction_roll)),
            self.strength,
            self.status.clone(),
        )
    }
}

fn require_finite(values: &[f64], name: &str, allow_nan: bool) -> Result<(), StabilizerError> {
    for (i, v) in values.iter().enumerate() {
        if v.is_infinite() || (!allow_nan && v.is_nan()) {
            return argument(format!(
                "{name}[{i}] is {}: every path value must be a finite number (a correction may be NaN = undefined, never infinite). (Parameter '{name}')",
                format_r(*v)
            ));
        }
    }

    Ok(())
}
