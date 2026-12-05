//! Not a port of a C# file: the C# number conversions and `System.Math` members the colour code
//! uses whose Rust namesakes behave differently. (The transcendental functions are in
//! `crate::support::cmath`, `Math.Min/Max/Clamp` for doubles in `crate::support::dotnet_math`.)

/// `Math.Sign(double)` as a factor: 1, 0 or -1 (zero for both zeros, where Rust's `signum` gives +-1).
///
/// # Panics
/// For not-a-number, where .NET throws `ArithmeticException`.
#[inline]
pub(crate) fn sign(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else if value == 0.0 {
        0.0
    } else {
        panic!("Function does not accept floating point Not-a-Number values.")
    }
}

/// `MathF.Sign(float)` / `Math.Sign(float)` as a factor: 1, 0 or -1.
///
/// # Panics
/// For not-a-number, where .NET throws `ArithmeticException`.
#[inline]
pub(crate) fn sign_f32(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else if value == 0.0 {
        0.0
    } else {
        panic!("Function does not accept floating point Not-a-Number values.")
    }
}

/// `Math.Min(float, float)`: not-a-number when either value is, and -0 is smaller than +0.
#[inline]
pub(crate) fn min_f32(first: f32, second: f32) -> f32 {
    if first != second {
        if !first.is_nan() {
            return if first < second { first } else { second };
        }

        return first;
    }

    if first.is_sign_negative() { first } else { second }
}

/// `Math.Max(float, float)`: not-a-number when either value is, and +0 is larger than -0.
#[inline]
pub(crate) fn max_f32(first: f32, second: f32) -> f32 {
    if first != second {
        if !first.is_nan() {
            return if second < first { first } else { second };
        }

        return first;
    }

    if second.is_sign_negative() { first } else { second }
}

/// `Math.Clamp(float, float, float)` for bounds that are in order: a value that is not a number
/// stays not a number.
#[inline]
pub(crate) fn clamp_f32(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// `(ushort)value` for a double: .NET 9 and later convert to `int` first (saturating, not-a-number
/// gives 0) and then keep the low 16 bits. Rust's `value as u16` saturates at 65535 instead.
#[inline]
pub(crate) fn to_u16(value: f64) -> u16 {
    value as i32 as u16
}

/// `(ushort)value` for a float (see [`to_u16`]).
#[inline]
pub(crate) fn to_u16_f32(value: f32) -> u16 {
    value as i32 as u16
}

/// `(short)value` for a double (see [`to_u16`]).
#[inline]
pub(crate) fn to_i16(value: f64) -> i16 {
    value as i32 as i16
}

/// `(short)value` for a float (see [`to_u16`]).
#[inline]
pub(crate) fn to_i16_f32(value: f32) -> i16 {
    value as i32 as i16
}

/// `(byte)value` for a double (see [`to_u16`]).
#[inline]
pub(crate) fn to_u8(value: f64) -> u8 {
    value as i32 as u8
}

/// `(byte)value` for a float (see [`to_u16`]).
#[inline]
pub(crate) fn to_u8_f32(value: f32) -> u8 {
    value as i32 as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_follow_dotnet() {
        assert_eq!(0.0, sign(-0.0));
        assert_eq!(-1.0, sign(-3.5));
        assert_eq!(1.0, sign_f32(0.25));
        assert!(min_f32(f32::NAN, 1.0).is_nan());
        assert!(max_f32(1.0, f32::NAN).is_nan());
        assert!(clamp_f32(f32::NAN, 0.0, 1.0).is_nan());
        // 70000 = 0x11170: the low 16 bits are 0x1170.
        assert_eq!(0x1170, to_u16(70000.9));
        assert_eq!(65535, to_u16(-1.0));
        assert_eq!(0, to_u16(f64::NAN));
        assert_eq!(-32768, to_i16(32768.0));
        assert_eq!(0, to_u8_f32(256.0));
    }
}
