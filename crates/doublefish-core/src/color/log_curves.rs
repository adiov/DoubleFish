//! Port of src/DoubleFish.Core/Color/LogCurves.cs.
//!
//! Canon's log transfer curves (Canon Log, Canon Log 2, Canon Log 3) between scene linear light
//! and a full-range code value in 0..1. The constants and their sources are described in the C#
//! file.

use crate::support::cmath;

/// Which of Canon's log curves a clip was recorded with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub(crate) enum LogCurve {
    /// The original Canon Log.
    CanonLog = 0,

    /// Canon Log 2.
    CanonLog2 = 1,

    /// Canon Log 3.
    CanonLog3 = 2,
}

/// Canon's formulas take "x = reflectance / 0.9" as their input.
const REFLECTANCE_OF_UNIT_INPUT: f64 = 0.9;

/// Encodes scene linear light (0.18 = mid grey) as a code value of the curve.
///
/// The C# throws `ArgumentOutOfRangeException` for a value that is not a member of the enum; a
/// Rust `LogCurve` is always a member.
pub(crate) fn encode(curve: LogCurve, scene_linear: f64) -> f64 {
    let input = scene_linear / REFLECTANCE_OF_UNIT_INPUT;
    match curve {
        LogCurve::CanonLog => canon_log::SEGMENT.encode(input),
        LogCurve::CanonLog2 => canon_log2::SEGMENT.encode(input),
        LogCurve::CanonLog3 => canon_log3::encode(input),
    }
}

/// Decodes a code value of the curve to scene linear light: the inverse of [`encode`].
pub(crate) fn decode(curve: LogCurve, code_value: f64) -> f64 {
    let output = match curve {
        LogCurve::CanonLog => canon_log::SEGMENT.decode(code_value),
        LogCurve::CanonLog2 => canon_log2::SEGMENT.decode(code_value),
        LogCurve::CanonLog3 => canon_log3::decode(code_value),
    };
    output * REFLECTANCE_OF_UNIT_INPUT
}

/// The camera's own single-precision Canon Log 3 decode of a luma code value (no 0.9 scaling).
pub(crate) fn decode_canon_log3_camera_luma(code_value: f32) -> f32 {
    canon_log3::decode_camera_luma(code_value)
}

/// One logarithmic segment that is mirrored around its offset for negative inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MirroredLogSegment {
    slope: f64,
    gain: f64,
    offset: f64,
}

impl MirroredLogSegment {
    fn encode(&self, x: f64) -> f64 {
        if x < 0.0 {
            self.offset - self.slope * cmath::log10(-x * self.gain + 1.0)
        } else {
            self.offset + self.slope * cmath::log10(x * self.gain + 1.0)
        }
    }

    fn decode(&self, code: f64) -> f64 {
        if code < self.offset {
            -(cmath::pow(10.0, (self.offset - code) / self.slope) - 1.0) / self.gain
        } else {
            (cmath::pow(10.0, (code - self.offset) / self.slope) - 1.0) / self.gain
        }
    }
}

mod canon_log {
    use super::MirroredLogSegment;

    pub(super) const SEGMENT: MirroredLogSegment =
        MirroredLogSegment { slope: 0.45310179, gain: 10.1596, offset: 0.12512248 };
}

mod canon_log2 {
    use super::MirroredLogSegment;

    pub(super) const SEGMENT: MirroredLogSegment =
        MirroredLogSegment { slope: 0.24136077, gain: 87.09937546, offset: 0.092864125 };
}

mod canon_log3 {
    use crate::support::cmath;

    const LOG_SLOPE: f64 = 0.36726845;
    const LOG_GAIN: f64 = 14.98325;
    const UPPER_LOG_OFFSET: f64 = 0.12240537;
    const LOWER_LOG_OFFSET: f64 = 0.12783901;

    const LINEAR_SLOPE: f64 = 1.9754798;
    const LINEAR_OFFSET: f64 = 0.12512219;

    const LINEAR_SEGMENT_HALF_WIDTH: f64 = 0.014;

    const LINEAR_SEGMENT_LOWEST_CODE: f64 = 0.097465473;

    const LINEAR_SEGMENT_HIGHEST_CODE: f64 = 0.15277891;

    pub(super) fn encode(x: f64) -> f64 {
        if x < -LINEAR_SEGMENT_HALF_WIDTH {
            return LOWER_LOG_OFFSET - LOG_SLOPE * cmath::log10(-x * LOG_GAIN + 1.0);
        }

        if x <= LINEAR_SEGMENT_HALF_WIDTH {
            return LINEAR_SLOPE * x + LINEAR_OFFSET;
        }

        UPPER_LOG_OFFSET + LOG_SLOPE * cmath::log10(x * LOG_GAIN + 1.0)
    }

    pub(super) fn decode(code: f64) -> f64 {
        if code < LINEAR_SEGMENT_LOWEST_CODE {
            return -(cmath::pow(10.0, (LOWER_LOG_OFFSET - code) / LOG_SLOPE) - 1.0) / LOG_GAIN;
        }

        if code <= LINEAR_SEGMENT_HIGHEST_CODE {
            return (code - LINEAR_OFFSET) / LINEAR_SLOPE;
        }

        (cmath::pow(10.0, (code - UPPER_LOG_OFFSET) / LOG_SLOPE) - 1.0) / LOG_GAIN
    }

    pub(super) fn decode_camera_luma(code: f32) -> f32 {
        const INVERSE_LOG_SLOPE: f32 = 1.0 / (LOG_SLOPE as f32);
        const INVERSE_LOG_GAIN: f32 = 1.0 / (LOG_GAIN as f32);
        const INVERSE_LINEAR_SLOPE: f32 = 1.0 / (LINEAR_SLOPE as f32);
        if code < LINEAR_SEGMENT_LOWEST_CODE as f32 {
            return -(cmath::pow_f32(10.0, (LOWER_LOG_OFFSET as f32 - code) * INVERSE_LOG_SLOPE) - 1.0)
                * INVERSE_LOG_GAIN;
        }
        if code < LINEAR_SEGMENT_HIGHEST_CODE as f32 {
            return (code - LINEAR_OFFSET as f32) * INVERSE_LINEAR_SLOPE;
        }
        (cmath::pow_f32(10.0, (code - UPPER_LOG_OFFSET as f32) * INVERSE_LOG_SLOPE) - 1.0) * INVERSE_LOG_GAIN
    }
}
