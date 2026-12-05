//! Port of src/DoubleFish.Core/Api/DistortionCoefficients.cs.

use std::fmt;
use std::ops::Index;

use super::Error;
use crate::support::dotnet_text;

/// The six numbers that describe how a real lens departs from an ideal equidistant fisheye. They
/// are shared by both eyes of a lens.
///
/// **Meaning.** Let `t` be the angle between a ray and the lens axis, divided by 90 degrees (so
/// t = 1 is a ray arriving exactly sideways). An ideal equidistant fisheye puts that ray at a
/// distance of `Radius90Pixels x t` from the optical centre. The real lens puts it at
/// `Radius90Pixels x t x D(t)`, where
///
/// ```text
/// D(t) = 1 + (k1 t + k2 t^2 + k3 t^3 + k4 t^4 + k5 t^5 + k6 t^6) / 100
/// ```
///
/// The coefficients k1..k6 are therefore **percentages**: D(t) = 0.97 means the image point lies
/// 3 % closer to the centre than the ideal law says. There is no constant term, so D(0) = 1.
///
/// The list is immutable and compares by value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistortionCoefficients {
    percent_coefficients: [f64; DistortionCoefficients::COEFFICIENT_COUNT],
}

impl DistortionCoefficients {
    /// Number of coefficients the polynomial has: the powers t^1 to t^6.
    pub const COEFFICIENT_COUNT: usize = 6;

    /// Divides the polynomial sum: the coefficients are percentages.
    const PERCENT_TO_FRACTION: f64 = 1.0 / 100.0;

    /// All coefficients zero: D(t) = 1 everywhere, an ideal equidistant fisheye.
    pub const NONE: DistortionCoefficients = DistortionCoefficients { percent_coefficients: [0.0; Self::COEFFICIENT_COUNT] };

    /// Creates the list from exactly six finite values, k1 first (k1..k6 in percent).
    ///
    /// Fails with [`Error::Argument`] when there are not exactly six values or one is not finite.
    pub fn new(percent_coefficients: &[f64]) -> Result<DistortionCoefficients, Error> {
        let Ok(copy) = <[f64; Self::COEFFICIENT_COUNT]>::try_from(percent_coefficients) else {
            return Err(Error::argument(
                format!(
                    "Exactly {} distortion coefficients are required, but {} were given.",
                    Self::COEFFICIENT_COUNT,
                    percent_coefficients.len()
                ),
                "percentCoefficients",
            ));
        };

        if copy.iter().any(|value| !value.is_finite()) {
            return Err(Error::argument("Every distortion coefficient must be a finite number.", "percentCoefficients"));
        }

        Ok(DistortionCoefficients { percent_coefficients: copy })
    }

    /// Always [`Self::COEFFICIENT_COUNT`].
    pub fn count(&self) -> usize {
        Self::COEFFICIENT_COUNT
    }

    /// The six values, k1 first.
    pub fn as_slice(&self) -> &[f64] {
        &self.percent_coefficients
    }

    /// The six values in order, k1 first.
    pub fn iter(&self) -> std::slice::Iter<'_, f64> {
        self.percent_coefficients.iter()
    }

    /// The factor D(t) by which the real image radius differs from the ideal equidistant radius
    /// (see the type's description for the formula). `normalised_field_angle` is t: the angle
    /// from the lens axis divided by 90 degrees.
    pub fn distortion_factor(&self, normalised_field_angle: f64) -> f64 {
        // Horner's scheme for k1 t + k2 t^2 + ... + k6 t^6, highest power first.
        let mut sum = 0.0;
        for index in (0..Self::COEFFICIENT_COUNT).rev() {
            sum = (sum + self.percent_coefficients[index]) * normalised_field_angle;
        }

        1.0 + (sum * Self::PERCENT_TO_FRACTION)
    }
}

impl Default for DistortionCoefficients {
    fn default() -> Self {
        Self::NONE
    }
}

/// Coefficient by zero-based index: index 0 is k1 (the factor of t), index 5 is k6 (the factor of t^6).
impl Index<usize> for DistortionCoefficients {
    type Output = f64;

    fn index(&self, index: usize) -> &f64 {
        &self.percent_coefficients[index]
    }
}

impl<'coefficients> IntoIterator for &'coefficients DistortionCoefficients {
    type Item = &'coefficients f64;
    type IntoIter = std::slice::Iter<'coefficients, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The six values, culture-independent, for example "[0.002968, -6.548597, ...]".
impl fmt::Display for DistortionCoefficients {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values: Vec<String> = self.percent_coefficients.iter().map(|value| dotnet_text::format_double(*value)).collect();
        write!(formatter, "[{}]", values.join(", "))
    }
}
