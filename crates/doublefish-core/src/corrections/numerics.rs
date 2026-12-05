//! The part of System.Numerics the Corrections folder uses: `Vector3`, `Vector4` and `Quaternion`
//! in single precision. Not a port of a C# file of this repository.
//!
//! Every function follows the .NET 10 implementation operation by operation, because the last
//! bit of these results reaches the stabilization path. .NET 10 computes these types through
//! `Vector128<float>`; what that means for the order of the scalar operations is written at each
//! function. All of them were compared bit for bit with .NET 10 on x64 (see the tests at the end
//! of `tests/numerics_tests.rs`).

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::support::cmath;

/// `Vector128.Dot` of four lanes: the products are added in pairs, (0 + 1) + (2 + 3).
#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}

/// `float.Max` for one lane of `Vector128.Max`: not-a-number wins, and +0 is larger than -0.
#[inline]
fn max_lane(first: f32, second: f32) -> f32 {
    if first != second {
        if !first.is_nan() {
            return if second < first { first } else { second };
        }

        return first;
    }

    if second.is_sign_negative() { first } else { second }
}

/// `float.Min` for one lane of `Vector128.Min`: not-a-number wins, and -0 is smaller than +0.
#[inline]
fn min_lane(first: f32, second: f32) -> f32 {
    if first != second {
        if !first.is_nan() {
            return if first < second { first } else { second };
        }

        return first;
    }

    if first.is_sign_negative() { first } else { second }
}

/// `System.Numerics.Vector3`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Vector3 {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl Vector3 {
    /// `Vector3.Zero`.
    pub(crate) const ZERO: Vector3 = Vector3::new(0.0, 0.0, 0.0);
    /// `Vector3.UnitX`.
    pub(crate) const UNIT_X: Vector3 = Vector3::new(1.0, 0.0, 0.0);
    /// `Vector3.UnitY`.
    pub(crate) const UNIT_Y: Vector3 = Vector3::new(0.0, 1.0, 0.0);
    /// `Vector3.UnitZ`.
    pub(crate) const UNIT_Z: Vector3 = Vector3::new(0.0, 0.0, 1.0);

    /// `new Vector3(x, y, z)`.
    pub(crate) const fn new(x: f32, y: f32, z: f32) -> Vector3 {
        Vector3 { x, y, z }
    }

    /// `new Vector3(value)`: the same value in every component.
    pub(crate) const fn splat(value: f32) -> Vector3 {
        Vector3 { x: value, y: value, z: value }
    }

    /// `Vector3.Dot`: `Vector128.Dot` with a fourth lane of zero.
    #[inline]
    pub(crate) fn dot(vector1: Vector3, vector2: Vector3) -> f32 {
        dot4([vector1.x, vector1.y, vector1.z, 0.0], [vector2.x, vector2.y, vector2.z, 0.0])
    }

    /// `Vector3.Cross`.
    #[inline]
    pub(crate) fn cross(vector1: Vector3, vector2: Vector3) -> Vector3 {
        Vector3::new(
            vector1.y * vector2.z - vector1.z * vector2.y,
            vector1.z * vector2.x - vector1.x * vector2.z,
            vector1.x * vector2.y - vector1.y * vector2.x,
        )
    }

    /// `Vector3.LengthSquared()`.
    #[inline]
    pub(crate) fn length_squared(self) -> f32 {
        Vector3::dot(self, self)
    }

    /// `Vector3.Length()`.
    #[inline]
    pub(crate) fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// `Vector3.Normalize`: a division of every component by the length (no reciprocal).
    #[inline]
    pub(crate) fn normalize(value: Vector3) -> Vector3 {
        value / value.length()
    }

    /// `Vector3.DistanceSquared`.
    #[inline]
    pub(crate) fn distance_squared(value1: Vector3, value2: Vector3) -> f32 {
        (value1 - value2).length_squared()
    }

    /// `Vector3.Transform(Vector3, Quaternion)`. .NET 10 computes
    /// `rotation * ((value, 1) * conjugate(rotation))` with the quaternion product below and keeps
    /// the vector part.
    #[inline]
    pub(crate) fn transform(value: Vector3, rotation: Quaternion) -> Vector3 {
        let conjugate = Quaternion::conjugate(rotation);
        // `Quaternion.Concatenate(a, b)` is `b * a`.
        let temp = Quaternion::new(value.x, value.y, value.z, 1.0) * conjugate;
        let result = rotation * temp;
        Vector3::new(result.x, result.y, result.z)
    }

    /// `Vector3.Clamp`: `Min(Max(value, min), max)` in every component.
    #[inline]
    pub(crate) fn clamp(value1: Vector3, min: Vector3, max: Vector3) -> Vector3 {
        Vector3::new(
            min_lane(max_lane(value1.x, min.x), max.x),
            min_lane(max_lane(value1.y, min.y), max.y),
            min_lane(max_lane(value1.z, min.z), max.z),
        )
    }
}

impl Add for Vector3 {
    type Output = Vector3;

    #[inline]
    fn add(self, right: Vector3) -> Vector3 {
        Vector3::new(self.x + right.x, self.y + right.y, self.z + right.z)
    }
}

impl AddAssign for Vector3 {
    #[inline]
    fn add_assign(&mut self, right: Vector3) {
        *self = *self + right;
    }
}

impl Sub for Vector3 {
    type Output = Vector3;

    #[inline]
    fn sub(self, right: Vector3) -> Vector3 {
        Vector3::new(self.x - right.x, self.y - right.y, self.z - right.z)
    }
}

impl Neg for Vector3 {
    type Output = Vector3;

    #[inline]
    fn neg(self) -> Vector3 {
        Vector3::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f32> for Vector3 {
    type Output = Vector3;

    #[inline]
    fn mul(self, right: f32) -> Vector3 {
        Vector3::new(self.x * right, self.y * right, self.z * right)
    }
}

impl Mul<Vector3> for f32 {
    type Output = Vector3;

    /// `float * Vector3` is `Vector3 * float` in .NET.
    #[inline]
    fn mul(self, right: Vector3) -> Vector3 {
        right * self
    }
}

impl Div<f32> for Vector3 {
    type Output = Vector3;

    #[inline]
    fn div(self, right: f32) -> Vector3 {
        Vector3::new(self.x / right, self.y / right, self.z / right)
    }
}

/// `System.Numerics.Vector4`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Vector4 {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
    pub(crate) w: f32,
}

impl Vector4 {
    /// `Vector4.Zero`.
    pub(crate) const ZERO: Vector4 = Vector4::new(0.0, 0.0, 0.0, 0.0);

    /// `new Vector4(x, y, z, w)`.
    pub(crate) const fn new(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
        Vector4 { x, y, z, w }
    }

    /// `Vector4.Length()`.
    #[inline]
    pub(crate) fn length(self) -> f32 {
        dot4([self.x, self.y, self.z, self.w], [self.x, self.y, self.z, self.w]).sqrt()
    }

    /// `Vector4.Normalize`: a division of every component by the length.
    #[inline]
    pub(crate) fn normalize(vector: Vector4) -> Vector4 {
        let length = vector.length();
        Vector4::new(vector.x / length, vector.y / length, vector.z / length, vector.w / length)
    }
}

impl Add for Vector4 {
    type Output = Vector4;

    #[inline]
    fn add(self, right: Vector4) -> Vector4 {
        Vector4::new(self.x + right.x, self.y + right.y, self.z + right.z, self.w + right.w)
    }
}

impl AddAssign for Vector4 {
    #[inline]
    fn add_assign(&mut self, right: Vector4) {
        *self = *self + right;
    }
}

impl Mul<f32> for Vector4 {
    type Output = Vector4;

    #[inline]
    fn mul(self, right: f32) -> Vector4 {
        Vector4::new(self.x * right, self.y * right, self.z * right, self.w * right)
    }
}

/// `System.Numerics.Quaternion`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Quaternion {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
    pub(crate) w: f32,
}

impl Quaternion {
    /// `Quaternion.Identity`.
    pub(crate) const IDENTITY: Quaternion = Quaternion::new(0.0, 0.0, 0.0, 1.0);

    /// `new Quaternion(x, y, z, w)`.
    pub(crate) const fn new(x: f32, y: f32, z: f32, w: f32) -> Quaternion {
        Quaternion { x, y, z, w }
    }

    /// `Quaternion.Dot`.
    #[inline]
    pub(crate) fn dot(quaternion1: Quaternion, quaternion2: Quaternion) -> f32 {
        dot4(
            [quaternion1.x, quaternion1.y, quaternion1.z, quaternion1.w],
            [quaternion2.x, quaternion2.y, quaternion2.z, quaternion2.w],
        )
    }

    /// `Quaternion.Length()`.
    #[inline]
    pub(crate) fn length(self) -> f32 {
        Quaternion::dot(self, self).sqrt()
    }

    /// `Quaternion.Normalize`: a division of every component by the length.
    #[inline]
    pub(crate) fn normalize(value: Quaternion) -> Quaternion {
        let length = value.length();
        Quaternion::new(value.x / length, value.y / length, value.z / length, value.w / length)
    }

    /// `Quaternion.Conjugate`.
    #[inline]
    pub(crate) fn conjugate(value: Quaternion) -> Quaternion {
        Quaternion::new(value.x * -1.0, value.y * -1.0, value.z * -1.0, value.w * 1.0)
    }

    /// `Quaternion.CreateFromAxisAngle`.
    #[inline]
    pub(crate) fn create_from_axis_angle(axis: Vector3, angle: f32) -> Quaternion {
        let half = angle * 0.5;
        let s = cmath::sin_f32(half);
        let c = cmath::cos_f32(half);
        Quaternion::new(axis.x * s, axis.y * s, axis.z * s, 1.0 * c)
    }

    /// `Quaternion.Slerp`.
    pub(crate) fn slerp(quaternion1: Quaternion, quaternion2: Quaternion, amount: f32) -> Quaternion {
        const SLERP_EPSILON: f32 = 1e-6;

        let mut cos_omega = Quaternion::dot(quaternion1, quaternion2);
        let mut sign = 1.0_f32;
        if cos_omega < 0.0 {
            cos_omega = -cos_omega;
            sign = -1.0;
        }

        let (s1, s2);
        if cos_omega > (1.0 - SLERP_EPSILON) {
            // Too close, do straight linear interpolation.
            s1 = 1.0 - amount;
            s2 = amount * sign;
        } else {
            let omega = cmath::acos_f32(cos_omega);
            let inv_sin_omega = 1.0 / cmath::sin_f32(omega);
            s1 = cmath::sin_f32((1.0 - amount) * omega) * inv_sin_omega;
            s2 = cmath::sin_f32(amount * omega) * inv_sin_omega * sign;
        }

        (quaternion1 * s1) + (quaternion2 * s2)
    }
}

impl Mul for Quaternion {
    type Output = Quaternion;

    /// `Quaternion * Quaternion`. .NET 10 starts from `right * left.W` and adds three shuffled
    /// products of `right` with `left.X`, `left.Y` and `left.Z`, each multiplied by a vector of
    /// +1 and -1 inside a fused multiply-add. Multiplying by +1 or -1 is exact, so the fused
    /// operation is an ordinary addition or subtraction of the product here.
    #[inline]
    fn mul(self, right: Quaternion) -> Quaternion {
        let left = self;
        let mut x = right.x * left.w;
        let mut y = right.y * left.w;
        let mut z = right.z * left.w;
        let mut w = right.w * left.w;

        x += right.w * left.x;
        y -= right.z * left.x;
        z += right.y * left.x;
        w -= right.x * left.x;

        x += right.z * left.y;
        y += right.w * left.y;
        z -= right.x * left.y;
        w -= right.y * left.y;

        x -= right.y * left.z;
        y += right.x * left.z;
        z += right.w * left.z;
        w -= right.z * left.z;

        Quaternion::new(x, y, z, w)
    }
}

impl Mul<f32> for Quaternion {
    type Output = Quaternion;

    #[inline]
    fn mul(self, right: f32) -> Quaternion {
        Quaternion::new(self.x * right, self.y * right, self.z * right, self.w * right)
    }
}

impl Add for Quaternion {
    type Output = Quaternion;

    #[inline]
    fn add(self, right: Quaternion) -> Quaternion {
        Quaternion::new(self.x + right.x, self.y + right.y, self.z + right.z, self.w + right.w)
    }
}
