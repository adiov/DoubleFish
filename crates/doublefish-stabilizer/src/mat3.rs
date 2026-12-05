//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Mat3.cs.

use crate::dotnet::{clamp_f64, cmath};

/// 3x3 rotation matrix, row-major, used as "matrix times column vector".
/// Frame (note 03, 1.2): x right, y up, forward = -z, right-handed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m00: f64,
    pub m01: f64,
    pub m02: f64,
    pub m10: f64,
    pub m11: f64,
    pub m12: f64,
    pub m20: f64,
    pub m21: f64,
    pub m22: f64,
}

impl Default for Mat3 {
    fn default() -> Self {
        Mat3::IDENTITY
    }
}

impl Mat3 {
    pub const IDENTITY: Mat3 = Mat3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);

    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        m00: f64,
        m01: f64,
        m02: f64,
        m10: f64,
        m11: f64,
        m12: f64,
        m20: f64,
        m21: f64,
        m22: f64,
    ) -> Mat3 {
        Mat3 {
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
        }
    }

    /// Rx(a) = [[1,0,0],[0,c,-s],[0,s,c]] (note 03, 1.3). Angle in radians.
    pub fn rx(a: f64) -> Mat3 {
        let (c, s) = (cmath::cos(a), cmath::sin(a));
        Mat3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
    }

    /// Ry(a) = [[c,0,s],[0,1,0],[-s,0,c]] (note 03, 1.3). Angle in radians.
    pub fn ry(a: f64) -> Mat3 {
        let (c, s) = (cmath::cos(a), cmath::sin(a));
        Mat3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
    }

    /// Rz(a) = [[c,-s,0],[s,c,0],[0,0,1]] (note 03, 1.3). Angle in radians.
    pub fn rz(a: f64) -> Mat3 {
        let (c, s) = (cmath::cos(a), cmath::sin(a));
        Mat3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    }

    pub fn transpose(&self) -> Mat3 {
        Mat3::new(
            self.m00, self.m10, self.m20, self.m01, self.m11, self.m21, self.m02, self.m12,
            self.m22,
        )
    }

    pub fn apply(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        (
            self.m00 * x + self.m01 * y + self.m02 * z,
            self.m10 * x + self.m11 * y + self.m12 * z,
            self.m20 * x + self.m21 * y + self.m22 * z,
        )
    }

    /// Rotation angle (radians) of this matrix; 0 for the identity.
    pub fn angle(&self) -> f64 {
        let c = (self.m00 + self.m11 + self.m22 - 1.0) * 0.5;
        cmath::acos(clamp_f64(c, -1.0, 1.0))
    }

    /// The helper order of the reference remap (note 03, 1.3; note 06, 1.1):
    /// Rz(roll) * Rx(psi) * Ry(lambda). Angles in radians.
    pub fn from_roll_psi_lambda(roll: f64, psi: f64, lambda: f64) -> Mat3 {
        Mat3::rz(roll) * Mat3::rx(psi) * Mat3::ry(lambda)
    }

    /// Inverse of [`Mat3::from_roll_psi_lambda`] for |psi| below 90 degrees. Returns (roll, psi, lambda).
    pub fn to_roll_psi_lambda(&self) -> (f64, f64, f64) {
        let psi = cmath::asin(clamp_f64(self.m21, -1.0, 1.0));
        let lambda = cmath::atan2(-self.m20, self.m22);
        let roll = cmath::atan2(-self.m01, self.m11);
        (roll, psi, lambda)
    }

    /// Rotation by the rotation vector (wx, wy, wz) (axis times angle, radians).
    pub fn from_rotation_vector(wx: f64, wy: f64, wz: f64) -> Mat3 {
        let angle = (wx * wx + wy * wy + wz * wz).sqrt();
        if angle < 1e-14 {
            return Mat3::IDENTITY;
        }

        let (x, y, z) = (wx / angle, wy / angle, wz / angle);
        let (c, s) = (cmath::cos(angle), cmath::sin(angle));
        let t = 1.0 - c;
        Mat3::new(
            t * x * x + c,
            t * x * y - s * z,
            t * x * z + s * y,
            t * x * y + s * z,
            t * y * y + c,
            t * y * z - s * x,
            t * x * z - s * y,
            t * y * z + s * x,
            t * z * z + c,
        )
    }
}

impl std::ops::Mul for Mat3 {
    type Output = Mat3;

    fn mul(self, b: Mat3) -> Mat3 {
        let a = self;
        Mat3::new(
            a.m00 * b.m00 + a.m01 * b.m10 + a.m02 * b.m20,
            a.m00 * b.m01 + a.m01 * b.m11 + a.m02 * b.m21,
            a.m00 * b.m02 + a.m01 * b.m12 + a.m02 * b.m22,
            a.m10 * b.m00 + a.m11 * b.m10 + a.m12 * b.m20,
            a.m10 * b.m01 + a.m11 * b.m11 + a.m12 * b.m21,
            a.m10 * b.m02 + a.m11 * b.m12 + a.m12 * b.m22,
            a.m20 * b.m00 + a.m21 * b.m10 + a.m22 * b.m20,
            a.m20 * b.m01 + a.m21 * b.m11 + a.m22 * b.m21,
            a.m20 * b.m02 + a.m21 * b.m12 + a.m22 * b.m22,
        )
    }
}
