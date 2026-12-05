//! Port of src/DoubleFish.Core/Color/Matrix3x3.cs.

use super::{Error, Result};

/// A colour triple: R, G, B or CIE X, Y, Z depending on context.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Vector3 {
    /// First component (red, or CIE X).
    pub(crate) x: f64,
    /// Second component (green, or CIE Y).
    pub(crate) y: f64,
    /// Third component (blue, or CIE Z).
    pub(crate) z: f64,
}

impl Vector3 {
    pub(crate) const fn new(x: f64, y: f64, z: f64) -> Vector3 {
        Vector3 { x, y, z }
    }
}

/// A 3x3 matrix of doubles, used for linear colour conversions
/// (RGB to CIE XYZ, XYZ to RGB, chromatic adaptation).
///
/// Convention: column vectors. `m.transform(v)` computes M * v, and `a.multiply(b)` computes
/// A * B, i.e. the matrix that applies B first and A second.
// Element names are m<row><column>, both counted from 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Matrix3x3 {
    pub(crate) m11: f64,
    pub(crate) m12: f64,
    pub(crate) m13: f64,
    pub(crate) m21: f64,
    pub(crate) m22: f64,
    pub(crate) m23: f64,
    pub(crate) m31: f64,
    pub(crate) m32: f64,
    pub(crate) m33: f64,
}

impl Matrix3x3 {
    /// The matrix that leaves every vector unchanged.
    pub(crate) const IDENTITY: Matrix3x3 = Matrix3x3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);

    /// Creates a matrix from its elements, given row by row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        m11: f64,
        m12: f64,
        m13: f64,
        m21: f64,
        m22: f64,
        m23: f64,
        m31: f64,
        m32: f64,
        m33: f64,
    ) -> Matrix3x3 {
        Matrix3x3 { m11, m12, m13, m21, m22, m23, m31, m32, m33 }
    }

    /// Builds the matrix whose three columns are the given vectors.
    pub(crate) fn from_columns(first: Vector3, second: Vector3, third: Vector3) -> Matrix3x3 {
        Matrix3x3::new(first.x, second.x, third.x, first.y, second.y, third.y, first.z, second.z, third.z)
    }

    /// Builds a matrix that scales each component separately.
    pub(crate) fn diagonal(first: f64, second: f64, third: f64) -> Matrix3x3 {
        Matrix3x3::new(first, 0.0, 0.0, 0.0, second, 0.0, 0.0, 0.0, third)
    }

    /// Computes this * vector.
    #[inline]
    pub(crate) fn transform(&self, vector: Vector3) -> Vector3 {
        Vector3::new(
            self.m11 * vector.x + self.m12 * vector.y + self.m13 * vector.z,
            self.m21 * vector.x + self.m22 * vector.y + self.m23 * vector.z,
            self.m31 * vector.x + self.m32 * vector.y + self.m33 * vector.z,
        )
    }

    /// Computes this * `right`: the combined matrix that applies `right` first and this matrix second.
    pub(crate) fn multiply(&self, right: Matrix3x3) -> Matrix3x3 {
        Matrix3x3::new(
            self.m11 * right.m11 + self.m12 * right.m21 + self.m13 * right.m31,
            self.m11 * right.m12 + self.m12 * right.m22 + self.m13 * right.m32,
            self.m11 * right.m13 + self.m12 * right.m23 + self.m13 * right.m33,
            self.m21 * right.m11 + self.m22 * right.m21 + self.m23 * right.m31,
            self.m21 * right.m12 + self.m22 * right.m22 + self.m23 * right.m32,
            self.m21 * right.m13 + self.m22 * right.m23 + self.m23 * right.m33,
            self.m31 * right.m11 + self.m32 * right.m21 + self.m33 * right.m31,
            self.m31 * right.m12 + self.m32 * right.m22 + self.m33 * right.m32,
            self.m31 * right.m13 + self.m32 * right.m23 + self.m33 * right.m33,
        )
    }

    /// The determinant; zero means the matrix cannot be inverted.
    pub(crate) fn determinant(&self) -> f64 {
        self.m11 * (self.m22 * self.m33 - self.m23 * self.m32) - self.m12 * (self.m21 * self.m33 - self.m23 * self.m31)
            + self.m13 * (self.m21 * self.m32 - self.m22 * self.m31)
    }

    /// Computes the inverse matrix (by cofactors, which is exact enough for 3x3 colour matrices).
    ///
    /// # Errors
    /// [`Error::InvalidOperation`] when the matrix is singular.
    pub(crate) fn invert(&self) -> Result<Matrix3x3> {
        let determinant = self.determinant();
        if determinant.abs() < 1e-15 {
            return Err(Error::InvalidOperation("The matrix is singular and cannot be inverted.".to_string()));
        }

        let scale = 1.0 / determinant;
        Ok(Matrix3x3::new(
            (self.m22 * self.m33 - self.m23 * self.m32) * scale,
            (self.m13 * self.m32 - self.m12 * self.m33) * scale,
            (self.m12 * self.m23 - self.m13 * self.m22) * scale,
            (self.m23 * self.m31 - self.m21 * self.m33) * scale,
            (self.m11 * self.m33 - self.m13 * self.m31) * scale,
            (self.m13 * self.m21 - self.m11 * self.m23) * scale,
            (self.m21 * self.m32 - self.m22 * self.m31) * scale,
            (self.m12 * self.m31 - self.m11 * self.m32) * scale,
            (self.m11 * self.m22 - self.m12 * self.m21) * scale,
        ))
    }

    /// [`Matrix3x3::invert`] for a matrix that is known to have an inverse (the matrices of the
    /// built-in colour spaces).
    ///
    /// # Panics
    /// When the matrix is singular, with the message of the C# exception.
    pub(crate) fn inverted(&self) -> Matrix3x3 {
        match self.invert() {
            Ok(inverse) => inverse,
            Err(error) => panic!("{error}"),
        }
    }
}
