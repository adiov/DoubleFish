//! Port of src/DoubleFish.Core/Api/ClipCalibrationResult.cs.

use super::{CalibrationSource, FactoryLensModel};

/// What `ClipCalibration.ReadAsync` found out about a clip's lens.
///
/// Two results are equal when every value is equal, including the text of the `notes` in order.
/// So reading the same unchanged clip twice gives equal results, and a caller can compare results
/// to see whether anything changed. (The C# writes `Equals` by hand for this; the derived
/// equality of a `Vec<String>` already compares text by text.)
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipCalibrationResult {
    /// How good the calibration is. [`CalibrationSource::None`] means `model` is `None` and the
    /// caller should fall back to lens presets or manual circles.
    pub source: CalibrationSource,

    /// The lens model for the clip's frame size, or `None` when `source` is [`CalibrationSource::None`].
    pub model: Option<FactoryLensModel>,

    /// Lens name as the camera wrote it into the clip, or `None` when the clip does not say. May
    /// be known even when `model` is `None` (a lens this program has no data for).
    pub lens_name: Option<String>,

    /// Camera model name as written into the clip, or `None` when the clip does not say.
    pub camera_model_name: Option<String>,

    /// Focal length in millimetres when the recording supplies it.
    pub focal_length_millimetres: Option<f64>,

    /// Plain-language remarks on how the result came about, fit to show to the user: what was
    /// missing, what failed validation, what was assumed. Empty when the clip's own lens data was
    /// read without any reservation.
    pub notes: Vec<String>,
}
