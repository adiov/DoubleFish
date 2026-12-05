//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Conventions.cs.

use crate::error::{argument, StabilizerError};
use crate::mat3::Mat3;

/// One sign (+1 or -1) per axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisSigns {
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
}

impl AxisSigns {
    pub const fn new(pan: f64, tilt: f64, roll: f64) -> AxisSigns {
        AxisSigns { pan, tilt, roll }
    }

    pub(crate) fn validate(&self, name: &str) -> Result<(), StabilizerError> {
        if self.pan.abs() != 1.0 || self.tilt.abs() != 1.0 || self.roll.abs() != 1.0 {
            return argument(format!("{name}: every sign must be +1 or -1."));
        }

        Ok(())
    }
}

/// EVERY sign convention of this module lives here and nowhere else.
///
/// Status (notes 05 section 8 item 2, 06 section 9 item 1): none of these has been validated on
/// footage of the reference application, because no stabilised reference export or trajectory
/// exists yet. `correction_to_is` and `is_to_mask` are seen directly in the reference;
/// `path_axis` is this module's choice, selected so that the whole chain (analysis, smoothing,
/// note-06 application) is self-consistent: with the defaults the correction really steadies the
/// picture (proved on synthetic data by the tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilizerConventions {
    /// Meaning of the path triple (pan, tilt, roll). A per-frame motion (p, t, r) in degrees stands
    /// for the camera-orientation increment (camera frame f to camera frame f-1)
    /// `Delta = Rz(path_axis.roll * r) * Rx(path_axis.tilt * t) * Ry(path_axis.pan * p)`,
    /// in the note-03 frame (x right, y up, forward -z). Default (+1, +1, -1).
    pub path_axis: AxisSigns,

    /// Stored correction (degrees) to the remap's (is_lambda, is_psi, is_roll): the reference scales
    /// the stored triple by (1000, 1000, -1000) to millidegrees (note 05, 5.1; note 06, 2.2).
    pub correction_to_is: AxisSigns,

    /// (is_lambda, is_psi, is_roll) to the terms averaged for the mask rotation: the reference
    /// averages (lambda, psi, -roll) (note 06, 3.2).
    pub is_to_mask: AxisSigns,
}

impl Default for StabilizerConventions {
    fn default() -> Self {
        StabilizerConventions::DEFAULT
    }
}

impl StabilizerConventions {
    pub const DEFAULT: StabilizerConventions = StabilizerConventions {
        path_axis: AxisSigns::new(1.0, 1.0, -1.0),
        correction_to_is: AxisSigns::new(1.0, 1.0, -1.0),
        is_to_mask: AxisSigns::new(1.0, 1.0, -1.0),
    };

    pub(crate) fn validate(&self) -> Result<(), StabilizerError> {
        self.path_axis.validate("PathAxis")?;
        self.correction_to_is.validate("CorrectionToIs")?;
        self.is_to_mask.validate("IsToMask")
    }
}

/// Conversions between a (pan, tilt, roll) triple in degrees and rotation matrices.
pub mod motion_model {
    use super::{Mat3, StabilizerConventions};

    const DEG: f64 = std::f64::consts::PI / 180.0;

    /// Camera-orientation increment for a motion triple: maps a ray given in camera frame f to the
    /// same world ray expressed in camera frame f-1. `None` = the default conventions.
    pub fn camera_increment(
        pan_deg: f64,
        tilt_deg: f64,
        roll_deg: f64,
        conventions: Option<&StabilizerConventions>,
    ) -> Mat3 {
        let s = conventions
            .unwrap_or(&StabilizerConventions::DEFAULT)
            .path_axis;
        Mat3::from_roll_psi_lambda(
            s.roll * roll_deg * DEG,
            s.tilt * tilt_deg * DEG,
            s.pan * pan_deg * DEG,
        )
    }

    /// The rotation the solver applies to the rays of the previous frame so that they land on the
    /// rays of the current frame: the transpose of [`camera_increment`].
    pub fn previous_to_current(
        pan_deg: f64,
        tilt_deg: f64,
        roll_deg: f64,
        conventions: Option<&StabilizerConventions>,
    ) -> Mat3 {
        camera_increment(pan_deg, tilt_deg, roll_deg, conventions).transpose()
    }

    /// Inverse of [`camera_increment`]. Returns (pan, tilt, roll) in degrees.
    pub fn from_camera_increment(
        increment: &Mat3,
        conventions: Option<&StabilizerConventions>,
    ) -> (f64, f64, f64) {
        let s = conventions
            .unwrap_or(&StabilizerConventions::DEFAULT)
            .path_axis;
        let (roll, psi, lambda) = increment.to_roll_psi_lambda();
        (
            s.pan * lambda / DEG,
            s.tilt * psi / DEG,
            s.roll * roll / DEG,
        )
    }
}
