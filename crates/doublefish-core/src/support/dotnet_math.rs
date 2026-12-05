//! `System.Math` functions whose results differ from the Rust methods of the same name.

/// `Math.Min(double, double)`: not-a-number when either value is (Rust's `f64::min` returns the
/// other value), and -0 is smaller than +0.
pub fn min(first: f64, second: f64) -> f64 {
    if first != second {
        if !first.is_nan() {
            return if first < second { first } else { second };
        }

        return first;
    }

    if first.is_sign_negative() { first } else { second }
}

/// `Math.Max(double, double)`: not-a-number when either value is, and +0 is larger than -0.
pub fn max(first: f64, second: f64) -> f64 {
    if first != second {
        if !first.is_nan() {
            return if second < first { first } else { second };
        }

        return first;
    }

    if second.is_sign_negative() { first } else { second }
}

/// `Math.Clamp(double, double, double)` for bounds that are in order: a value that is not a
/// number stays not a number.
pub fn clamp(value: f64, low: f64, high: f64) -> f64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// The sum of two doubles rounded to odd: the double sum when it is exact, otherwise the one of
/// the two doubles around the exact sum whose last bit is 1.
#[inline]
fn add_rounded_to_odd(first: f64, second: f64) -> f64 {
    let sum = first + second;
    if !sum.is_finite() {
        return sum;
    }

    // The exact error of the sum (Knuth's two-sum).
    let second_part = sum - first;
    let error = (first - (sum - second_part)) + (second - second_part);
    let bits = sum.to_bits();
    if error == 0.0 || bits & 1 == 1 {
        return sum;
    }

    // Inexact with an even last bit: the neighbour on the side of the error is the odd one. (A
    // sum of two doubles that is zero is exact, so `sum` is not zero here.)
    if (error > 0.0) == (sum > 0.0) {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// `MathF.FusedMultiplyAdd(x, y, addend)`: `x * y + addend` rounded once.
///
/// Not `f32::mul_add`: without the FMA instruction set that calls the C runtime's `fmaf`, which is
/// not correctly rounded in every runtime the toolchains link (measured on the GNU toolchain on
/// Windows, see PORTING.md). Here the product is exact in double precision (two 24-bit factors),
/// the sum is rounded to odd in double precision, and the one rounding to single precision that
/// follows is then the correct one. The result does not depend on the processor.
#[inline]
pub fn fused_multiply_add_f32(x: f32, y: f32, addend: f32) -> f32 {
    add_rounded_to_odd(f64::from(x) * f64::from(y), f64::from(addend)) as f32
}

/// `Math.FusedMultiplyAdd(x, y, addend)`: `x * y + addend` rounded once.
///
/// Not `f64::mul_add`, for the reason given at [`fused_multiply_add_f32`]. The product is split
/// into two doubles exactly (Dekker), and the three parts are added with one rounding to odd
/// before the final rounding (Boldo and Melquiond, "Emulation of a FMA and correctly rounded
/// sums"). That is exact while no intermediate value overflows or becomes subnormal; outside that
/// range (magnitudes beyond about 2^±480, infinities, not-a-number) this falls back to
/// `f64::mul_add`.
pub fn fused_multiply_add_f64(x: f64, y: f64, addend: f64) -> f64 {
    const LOW: f64 = 3.2e-145; // about 2^-480
    const HIGH: f64 = 3.1e144; // about 2^480
    let in_range = |value: f64| value == 0.0 || (value.abs() > LOW && value.abs() < HIGH);
    if !(in_range(x) && in_range(y) && in_range(addend)) {
        return x.mul_add(y, addend);
    }

    if x == 0.0 || y == 0.0 {
        return x * y + addend;
    }

    // Dekker's exact product: x * y = high + low.
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let split = |value: f64| {
        let scaled = SPLITTER * value;
        let upper = scaled - (scaled - value);
        (upper, value - upper)
    };
    let high = x * y;
    let (x_upper, x_lower) = split(x);
    let (y_upper, y_lower) = split(y);
    let low = ((x_upper * y_upper - high) + x_upper * y_lower + x_lower * y_upper) + x_lower * y_lower;

    // addend + high = sum + error, exactly.
    let sum = addend + high;
    let high_part = sum - addend;
    let error = (addend - (sum - high_part)) + (high - high_part);
    sum + add_rounded_to_odd(error, low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_multiply_add_f32_rounds_once() {
        // Where the product rounded to a float first gives another result.
        let x = 1.0_f32 + f32::EPSILON;
        assert_eq!(f32::EPSILON * f32::EPSILON, fused_multiply_add_f32(x, x, -(1.0 + 2.0 * f32::EPSILON)));
        // The product is 64 - 2^-40. The sum lies 2^-40 below the middle of two floats (2^30 + 128
        // and 2^30 + 256); as a double it is that middle, which would round to the even upper float.
        let step = 2.0_f32.powi(-20);
        let lower = 2.0_f32.powi(30) + 128.0;
        assert_eq!(lower, fused_multiply_add_f32(8.0 + step, 8.0 - step, lower));
        assert_eq!(-lower, fused_multiply_add_f32(-8.0 - step, 8.0 - step, -lower));
        assert!(fused_multiply_add_f32(f32::NAN, 1.0, 1.0).is_nan());
        assert_eq!(f32::INFINITY, fused_multiply_add_f32(f32::MAX, 2.0, 0.0));
    }

    #[test]
    fn fused_multiply_add_f64_rounds_once() {
        // Where the product rounded to a double first gives another result.
        let x = 1.0_f64 + f64::EPSILON;
        assert_eq!(f64::EPSILON * f64::EPSILON, fused_multiply_add_f64(x, x, -(1.0 + 2.0 * f64::EPSILON)));
        assert_eq!(0.0, x * x - (1.0 + 2.0 * f64::EPSILON));
        // The same construction as the single-precision case: the exact sum lies just below the
        // middle of two doubles, and the twice-rounded sum would land on the even upper one.
        let step = 2.0_f64.powi(-40);
        let lower = 2.0_f64.powi(59) + 128.0;
        assert_eq!(lower, fused_multiply_add_f64(8.0 + step, 8.0 - step, lower));
        assert_eq!(-lower, fused_multiply_add_f64(-8.0 - step, 8.0 - step, -lower));
        assert_eq!(7.0, fused_multiply_add_f64(2.0, 3.0, 1.0));
        assert_eq!(1.0, fused_multiply_add_f64(0.0, 3.0, 1.0));
        assert!(fused_multiply_add_f64(f64::NAN, 1.0, 1.0).is_nan());

        // Against exact integer arithmetic: 53-bit factors of up to 2^26 and 2^27 make a product
        // of up to 53 bits plus an addend that forces a rounding.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20000 {
            let a = (next() >> 11) as i128; // 53 bits
            let b = (next() >> 11) as i128;
            let c = ((next() >> 11) as i128) << 40;
            let sign = if next() & 1 == 0 { 1 } else { -1 };
            let exact = a * b + sign * c;
            let result = fused_multiply_add_f64(a as f64, b as f64, (sign * c) as f64);
            // `exact as f64` rounds an i128 to nearest, ties to even.
            assert_eq!(exact as f64, result, "{a} * {b} + {}", sign * c);
        }
    }

    #[test]
    fn min_and_max_pass_not_a_number_on_like_dotnet() {
        assert!(min(f64::NAN, 1.0).is_nan());
        assert!(min(1.0, f64::NAN).is_nan());
        assert!(max(f64::NAN, 1.0).is_nan());
        assert!(max(1.0, f64::NAN).is_nan());
        assert_eq!(1.0, min(1.0, 2.0));
        assert_eq!(2.0, max(1.0, 2.0));
        assert!(min(0.0, -0.0).is_sign_negative());
        assert!(max(-0.0, 0.0).is_sign_positive());
        assert!(clamp(f64::NAN, -1.0, 1.0).is_nan());
        assert_eq!(1.0, clamp(7.0, -1.0, 1.0));
    }
}
