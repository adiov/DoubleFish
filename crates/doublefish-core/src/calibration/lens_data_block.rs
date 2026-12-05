//! Port of src/DoubleFish.Core/Calibration/LensDataBlock.cs.

/// The lens geometry in the physical units the camera stores it in, before it is converted to
/// pixels for a particular frame size. Filled either from the lens data block of a clip
/// (`lens_data_block_parser`) or from the built-in design values of a lens type.
///
/// Lengths are whole nanometres measured on the sensor, relative to the centre of the recorded
/// sensor area, **x to the right and y upwards** (note: upwards, unlike pixel rows). Angles are
/// thousandths of a degree.
///
/// The first eight fields are `required` in the C#; `Default` gives them zero.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LensDataBlock {
    /// Design position of the left eye's image circle centre, x, nanometres from the sensor area centre (+ = right).
    pub(crate) left_circle_center_x_nanometres: i32,

    /// Design position of the left eye's image circle centre, y, nanometres (+ = up).
    pub(crate) left_circle_center_y_nanometres: i32,

    /// Design position of the right eye's image circle centre, x, nanometres (+ = right).
    pub(crate) right_circle_center_x_nanometres: i32,

    /// Design position of the right eye's image circle centre, y, nanometres (+ = up).
    pub(crate) right_circle_center_y_nanometres: i32,

    /// Diameter, in nanometres, that an ideal equidistant fisheye would give the image circle at the field of view below.
    pub(crate) image_circle_diameter_nanometres: i32,

    /// Full field of view that the diameter refers to, in thousandths of a degree.
    pub(crate) fov_millidegrees: i32,

    /// Distance between the two lens axes, nanometres.
    pub(crate) baseline_nanometres: i32,

    /// Distortion polynomial coefficients k1..k6, in percent.
    pub(crate) distortion_percent_coefficients: Vec<f64>,

    /// This unit's optical centre offset from the design position, left eye, x, nanometres (+ = right). Zero in design data.
    pub(crate) left_center_offset_x_nanometres: i32,

    /// This unit's optical centre offset, left eye, y, nanometres (+ = up).
    pub(crate) left_center_offset_y_nanometres: i32,

    /// This unit's optical centre offset, right eye, x, nanometres (+ = right).
    pub(crate) right_center_offset_x_nanometres: i32,

    /// This unit's optical centre offset, right eye, y, nanometres (+ = up).
    pub(crate) right_center_offset_y_nanometres: i32,

    /// Left eye roll angle in the camera's convention, thousandths of a degree.
    pub(crate) left_roll_millidegrees: i32,

    /// Left eye tilt angle (psi in our formulas), thousandths of a degree.
    pub(crate) left_psi_millidegrees: i32,

    /// Left eye pan angle (lambda in our formulas), thousandths of a degree.
    pub(crate) left_lambda_millidegrees: i32,

    /// Right eye roll angle, thousandths of a degree.
    pub(crate) right_roll_millidegrees: i32,

    /// Right eye tilt angle (psi in our formulas), thousandths of a degree.
    pub(crate) right_psi_millidegrees: i32,

    /// Right eye pan angle (lambda in our formulas), thousandths of a degree.
    pub(crate) right_lambda_millidegrees: i32,

    /// Left eye scale of the horizontal image distance, as a fraction of [`LensDataBlock::MAGNIFY_UNITY`].
    pub(crate) left_magnify_horizontal_raw: u32,

    /// Left eye scale of the vertical image distance, as a fraction of [`LensDataBlock::MAGNIFY_UNITY`].
    pub(crate) left_magnify_vertical_raw: u32,

    /// Right eye scale of the horizontal image distance, as a fraction of [`LensDataBlock::MAGNIFY_UNITY`].
    pub(crate) right_magnify_horizontal_raw: u32,

    /// Right eye scale of the vertical image distance, as a fraction of [`LensDataBlock::MAGNIFY_UNITY`].
    pub(crate) right_magnify_vertical_raw: u32,

    /// Left eye calibration shift (x, y), nanometres.
    pub(crate) left_calibration_shift_nanometres: (i32, i32),

    /// Right eye calibration shift (x, y), nanometres.
    pub(crate) right_calibration_shift_nanometres: (i32, i32),
}

impl LensDataBlock {
    /// A magnification field holds this value for "exactly design size" (the field is a fraction of 16384).
    pub(crate) const MAGNIFY_UNITY: i32 = 16384;
}

impl Default for LensDataBlock {
    fn default() -> LensDataBlock {
        LensDataBlock {
            left_circle_center_x_nanometres: 0,
            left_circle_center_y_nanometres: 0,
            right_circle_center_x_nanometres: 0,
            right_circle_center_y_nanometres: 0,
            image_circle_diameter_nanometres: 0,
            fov_millidegrees: 0,
            baseline_nanometres: 0,
            distortion_percent_coefficients: Vec::new(),
            left_center_offset_x_nanometres: 0,
            left_center_offset_y_nanometres: 0,
            right_center_offset_x_nanometres: 0,
            right_center_offset_y_nanometres: 0,
            left_roll_millidegrees: 0,
            left_psi_millidegrees: 0,
            left_lambda_millidegrees: 0,
            right_roll_millidegrees: 0,
            right_psi_millidegrees: 0,
            right_lambda_millidegrees: 0,
            left_magnify_horizontal_raw: LensDataBlock::MAGNIFY_UNITY as u32,
            left_magnify_vertical_raw: LensDataBlock::MAGNIFY_UNITY as u32,
            right_magnify_horizontal_raw: LensDataBlock::MAGNIFY_UNITY as u32,
            right_magnify_vertical_raw: LensDataBlock::MAGNIFY_UNITY as u32,
            left_calibration_shift_nanometres: (0, 0),
            right_calibration_shift_nanometres: (0, 0),
        }
    }
}
