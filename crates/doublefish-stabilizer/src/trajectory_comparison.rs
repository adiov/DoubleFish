//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/TrajectoryComparison.cs.

use std::fmt;

use crate::conventions::AxisSigns;
use crate::dotnet::{format_fixed, max_f64, min_f64};
use crate::error::{argument, StabilizerError};
use crate::trajectory::Trajectory;

/// Difference of one signal (one axis of the path, of the correction or of the per-frame motion) between two trajectories.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AxisDifference {
    /// rms of (a - b), degrees.
    pub rms: f64,
    /// Largest |a - b|, degrees.
    pub max: f64,
    /// Frame of the largest difference.
    pub max_frame: i32,
    /// rms of (a - b) after removing the mean difference (the note's acceptance test removes a constant offset).
    pub rms_offset_removed: f64,
    /// Pearson correlation of a and b; NaN when either is constant.
    pub correlation: f64,
    /// +1 or -1: the sign s that minimises rms(a - s * b). -1 names a sign error on this axis.
    pub best_sign: i32,
    /// rms of (a - best_sign * b), degrees.
    pub rms_with_best_sign: f64,
    /// Least-squares gain g of a = g * b (through the origin); 1 = same scale, negative = sign error.
    pub gain: f64,
}

/// Per-axis differences of one kind of signal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TripleDifference {
    pub pan: AxisDifference,
    pub tilt: AxisDifference,
    pub roll: AxisDifference,
}

/// Result of [`trajectory_comparison::compare`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrajectoryComparisonResult {
    pub frame_count: i32,
    /// Camera path, a against b.
    pub path: TripleDifference,
    /// Per-frame motion (first difference of the path): free of accumulated drift.
    pub motion: TripleDifference,
    /// Correction, a against b.
    pub correction: TripleDifference,
}

impl TrajectoryComparisonResult {
    /// The best-fit signs of the PATH per axis: what to pass to `Trajectory::with_path_signs` / flip in the path-axis convention.
    pub fn best_path_signs(&self) -> AxisSigns {
        fn sign(motion: &AxisDifference, path: &AxisDifference) -> f64 {
            if motion.correlation.is_nan() {
                path.best_sign as f64
            } else {
                motion.best_sign as f64
            }
        }

        AxisSigns::new(
            sign(&self.motion.pan, &self.path.pan),
            sign(&self.motion.tilt, &self.path.tilt),
            sign(&self.motion.roll, &self.path.roll),
        )
    }
}

impl fmt::Display for TrajectoryComparisonResult {
    /// The C# `ToString()` (invariant culture; the lines end with a plain line feed here).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "frames compared: {}", self.frame_count)?;
        writeln!(f, "signal      axis   rms(deg)   max(deg) @frame  rms-offset  corr      sign  rms(best sign)  gain")?;
        let row = |f: &mut fmt::Formatter<'_>, signal: &str, axis: &str, d: &AxisDifference| {
            writeln!(
                f,
                "{:<11} {:<5} {:>9}  {:>9} {:>6}  {:>10}  {:>8}  {:>4}  {:>14}  {:>7}",
                signal,
                axis,
                format_fixed(d.rms, 5),
                format_fixed(d.max, 5),
                d.max_frame,
                format_fixed(d.rms_offset_removed, 5),
                format_fixed(d.correlation, 5),
                if d.best_sign > 0 { "+" } else { "-" },
                format_fixed(d.rms_with_best_sign, 5),
                format_fixed(d.gain, 4)
            )
        };
        for (signal, triple) in [
            ("path", &self.path),
            ("motion", &self.motion),
            ("correction", &self.correction),
        ] {
            row(f, signal, "pan", &triple.pan)?;
            row(f, signal, "tilt", &triple.tilt)?;
            row(f, signal, "roll", &triple.roll)?;
        }

        let s = self.best_path_signs();
        let signed = |v: f64| if v < 0.0 { "-1" } else { "+1" };
        writeln!(
            f,
            "best-fit path signs (pan, tilt, roll): ({}, {}, {})",
            signed(s.pan),
            signed(s.tilt),
            signed(s.roll)
        )
    }
}

/// Compares two trajectories (ours against a reference one, or two of ours).
/// Compares the first min(a, b) frames. "a - b" everywhere; signs and gains describe how b has to be
/// changed to match a.
pub fn compare(
    a: &Trajectory,
    b: &Trajectory,
) -> Result<TrajectoryComparisonResult, StabilizerError> {
    let n = a.frame_count().min(b.frame_count());
    if n == 0 {
        return argument("Both trajectories must have at least one frame.");
    }

    fn diff(v: &[f64], n: usize) -> Vec<f64> {
        (1..n).map(|i| v[i] - v[i - 1]).collect()
    }

    let ni = n as i32;
    Ok(TrajectoryComparisonResult {
        frame_count: ni,
        path: TripleDifference {
            pan: axis(a.path_pan(), b.path_pan(), ni, 0),
            tilt: axis(a.path_tilt(), b.path_tilt(), ni, 0),
            roll: axis(a.path_roll(), b.path_roll(), ni, 0),
        },
        motion: TripleDifference {
            pan: axis(&diff(a.path_pan(), n), &diff(b.path_pan(), n), ni - 1, 1),
            tilt: axis(&diff(a.path_tilt(), n), &diff(b.path_tilt(), n), ni - 1, 1),
            roll: axis(&diff(a.path_roll(), n), &diff(b.path_roll(), n), ni - 1, 1),
        },
        correction: TripleDifference {
            pan: axis(a.correction_pan(), b.correction_pan(), ni, 0),
            tilt: axis(a.correction_tilt(), b.correction_tilt(), ni, 0),
            roll: axis(a.correction_roll(), b.correction_roll(), ni, 0),
        },
    })
}

/// The difference of the first `n` values of two signals; `frame_offset` (C# default 0) is added to the
/// reported frame of the largest difference.
pub fn axis(a: &[f64], b: &[f64], n: i32, frame_offset: i32) -> AxisDifference {
    if n <= 0 {
        return AxisDifference {
            best_sign: 1,
            correlation: f64::NAN,
            gain: f64::NAN,
            ..AxisDifference::default()
        };
    }

    let (mut sum_d, mut sum_d2, mut sum_s2, mut max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut max_frame = frame_offset;
    for i in 0..n as usize {
        let (d, s) = (a[i] - b[i], a[i] + b[i]);
        sum_d += d;
        sum_d2 += d * d;
        sum_s2 += s * s;
        if d.abs() > max {
            max = d.abs();
            max_frame = i as i32 + frame_offset;
        }

        sa += a[i];
        sb += b[i];
        saa += a[i] * a[i];
        sbb += b[i] * b[i];
        sab += a[i] * b[i];
    }

    let n = n as f64;
    let mean_d = sum_d / n;
    let (va, vb, cov) = (saa - sa * sa / n, sbb - sb * sb / n, sab - sa * sb / n);
    let correlation = if va > 1e-300 && vb > 1e-300 {
        cov / (va * vb).sqrt()
    } else {
        f64::NAN
    };
    let best_sign = if sum_s2 < sum_d2 { -1 } else { 1 };
    AxisDifference {
        rms: (sum_d2 / n).sqrt(),
        max,
        max_frame,
        rms_offset_removed: max_f64(0.0, sum_d2 / n - mean_d * mean_d).sqrt(),
        correlation,
        best_sign,
        rms_with_best_sign: (min_f64(sum_d2, sum_s2) / n).sqrt(),
        gain: if sbb > 1e-300 { sab / sbb } else { f64::NAN },
    }
}
