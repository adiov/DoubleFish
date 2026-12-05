//! Port of src/DoubleFish.Core/Corrections/StabilizationMath.cs.
//!
//! The C# calls `acos`, `asin` and `atan2` of `msvcrt.dll` on Windows on purpose: the reference
//! application's results were matched with that old runtime, whose results differ in the last
//! bits from the Universal C Runtime that `support::cmath` loads. This module does the same: on
//! Windows the three functions are loaded from `msvcrt.dll` at run time; on other systems (and if
//! the library could not be loaded) the std methods are used, as the C# uses `Math.*` there.

#[cfg(windows)]
mod msvcrt {
    use std::ffi::{c_void, CStr};
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    /// The address of a function of msvcrt.dll, or 0.
    pub(super) fn address(name: &CStr) -> usize {
        static MODULE: OnceLock<usize> = OnceLock::new();
        // SAFETY: the name is NUL-terminated; msvcrt.dll is a system library that stays loaded.
        let module = *MODULE.get_or_init(|| unsafe { LoadLibraryA(c"msvcrt.dll".as_ptr().cast()) } as usize);
        if module == 0 {
            return 0;
        }

        // SAFETY: a valid module handle and a NUL-terminated name.
        (unsafe { GetProcAddress(module as *mut c_void, name.as_ptr().cast()) }) as usize
    }
}

/// `StabilizationMath.Acos`: `acos` of msvcrt.dll on Windows, `Math.Acos` elsewhere.
pub(crate) fn acos(value: f64) -> f64 {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static FUNCTION: OnceLock<usize> = OnceLock::new();
        let address = *FUNCTION.get_or_init(|| msvcrt::address(c"acos"));
        if address != 0 {
            // SAFETY: the address of the C function `double acos(double)`.
            let function: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(address) };
            return unsafe { function(value) };
        }
    }
    value.acos()
}

/// `StabilizationMath.Asin`: `asin` of msvcrt.dll on Windows, `Math.Asin` elsewhere.
pub(crate) fn asin(value: f64) -> f64 {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static FUNCTION: OnceLock<usize> = OnceLock::new();
        let address = *FUNCTION.get_or_init(|| msvcrt::address(c"asin"));
        if address != 0 {
            // SAFETY: the address of the C function `double asin(double)`.
            let function: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(address) };
            return unsafe { function(value) };
        }
    }
    value.asin()
}

/// `StabilizationMath.Atan2`: `atan2` of msvcrt.dll on Windows, `Math.Atan2` elsewhere.
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static FUNCTION: OnceLock<usize> = OnceLock::new();
        let address = *FUNCTION.get_or_init(|| msvcrt::address(c"atan2"));
        if address != 0 {
            // SAFETY: the address of the C function `double atan2(double, double)`.
            let function: unsafe extern "C" fn(f64, f64) -> f64 = unsafe { std::mem::transmute(address) };
            return unsafe { function(y, x) };
        }
    }
    y.atan2(x)
}

/// `StabilizationMath.SinCos`: (sine, cosine), computed by hand so that every system gives the
/// same bits.
pub(crate) fn sin_cos(angle: f64) -> (f64, f64) {
    let magnitude = angle.abs();
    if magnitude < 7.450580596923828e-9 {
        return (angle, 1.0 - magnitude * magnitude * 0.5);
    }

    (1.0_f64.copysign(angle) * sine_reduced(magnitude), sine_reduced(magnitude + std::f64::consts::PI / 2.0))
}

// The constants are the C#'s, digit for digit (1/pi and pi in four parts).
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn sine_reduced(magnitude: f64) -> f64 {
    const ROUNDING_BIAS: f64 = 6755399441055744.0;
    let rounded = magnitude * 0.31830988618379069 + ROUNDING_BIAS;
    let turns = rounded - ROUNDING_BIAS;
    // Subtract the multiple of pi in four parts to retain precision near the axis.
    let mut reduced = magnitude - turns * 3.1415925025939941;
    reduced -= turns * 1.5099578831723193e-7;
    reduced -= turns * 1.078060505991553e-14;
    reduced -= turns * 6.5640070857470009e-22;
    let squared = reduced * reduced;
    if (rounded.to_bits() & 1) != 0 {
        reduced = -reduced;
    }

    let mut polynomial = -7.3733445331106646e-13;
    polynomial = polynomial * squared + 1.6048095404959637e-10;
    polynomial = polynomial * squared - 2.5051880273862881e-8;
    polynomial = polynomial * squared + 2.7557316600552628e-6;
    polynomial = polynomial * squared - 0.00019841269825056256;
    polynomial = polynomial * squared + 0.0083333333332855416;
    polynomial = polynomial * squared - 0.16666666666666186;
    (squared * polynomial) * reduced + reduced
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn the_legacy_runtime_is_found() {
        for name in [c"acos", c"asin", c"atan2"] {
            assert_ne!(0, msvcrt::address(name), "{name:?}");
        }
    }

    // A check of the wiring only: the runtimes legitimately differ in the last bits.
    #[test]
    fn functions_agree_with_std_closely() {
        for step in -1000..=1000 {
            let x = f64::from(step) * 0.001;
            assert!((acos(x) - x.acos()).abs() <= 1e-14, "acos({x})");
            assert!((asin(x) - x.asin()).abs() <= 1e-14, "asin({x})");
            assert!((atan2(x, 0.3) - x.atan2(0.3)).abs() <= 1e-14, "atan2({x}, 0.3)");
            let angle = x * 7.0;
            let (sine, cosine) = sin_cos(angle);
            assert!((sine - angle.sin()).abs() <= 1e-14 && (cosine - angle.cos()).abs() <= 1e-14, "sin_cos({angle})");
        }

        assert_eq!((0.0, 1.0), sin_cos(0.0));
        assert_eq!((-1e-9, 1.0), sin_cos(-1e-9));
    }
}
