//! The C runtime math functions behind .NET's `Math.*` and `MathF.*`.
//!
//! On Windows .NET calls the Universal C Runtime. Rust's std takes the same functions from another runtime on
//! the GNU toolchains, and the results differ in the last bit for a few percent of arguments (measured in the
//! stabilizer port, see PORTING.md). So on Windows these are loaded from `ucrtbase.dll` at run time; when
//! that fails, and on every other system, the std methods are used.
//!
//! Use these wherever the C# calls `Math.Sin`, `Math.Pow`, `MathF.Exp` and so on. `sqrt`, `abs`, `floor`,
//! `ceil`, `round` and `mul_add` are exact by definition and stay std methods.

#[cfg(windows)]
mod ucrt {
    use std::ffi::{c_void, CStr};
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    /// The address of a function of ucrtbase.dll, or null.
    pub fn address(name: &CStr) -> *mut c_void {
        static MODULE: OnceLock<usize> = OnceLock::new();
        // SAFETY: the name is NUL-terminated; ucrtbase.dll is a system library that stays loaded.
        let module = *MODULE.get_or_init(|| unsafe { LoadLibraryA(c"ucrtbase.dll".as_ptr().cast()) } as usize);
        if module == 0 {
            return std::ptr::null_mut();
        }
        // SAFETY: a valid module handle and a NUL-terminated name.
        unsafe { GetProcAddress(module as *mut c_void, name.as_ptr().cast()) }
    }
}

macro_rules! unary {
    ($name:ident, $c_name:literal, $type:ty, $std:ident) => {
        #[inline]
        pub fn $name(x: $type) -> $type {
            #[cfg(windows)]
            {
                use std::sync::OnceLock;
                static FUNCTION: OnceLock<usize> = OnceLock::new();
                let address = *FUNCTION.get_or_init(|| ucrt::address($c_name) as usize);
                if address != 0 {
                    // SAFETY: the address of the C function of this name, which takes and returns this type.
                    let function: unsafe extern "C" fn($type) -> $type = unsafe { std::mem::transmute(address) };
                    return unsafe { function(x) };
                }
            }
            x.$std()
        }
    };
}

macro_rules! binary {
    ($name:ident, $c_name:literal, $type:ty, $std:ident) => {
        #[inline]
        pub fn $name(x: $type, y: $type) -> $type {
            #[cfg(windows)]
            {
                use std::sync::OnceLock;
                static FUNCTION: OnceLock<usize> = OnceLock::new();
                let address = *FUNCTION.get_or_init(|| ucrt::address($c_name) as usize);
                if address != 0 {
                    // SAFETY: the address of the C function of this name, with two arguments of this type.
                    let function: unsafe extern "C" fn($type, $type) -> $type =
                        unsafe { std::mem::transmute(address) };
                    return unsafe { function(x, y) };
                }
            }
            x.$std(y)
        }
    };
}

// Math.*
unary!(sin, c"sin", f64, sin);
unary!(cos, c"cos", f64, cos);
unary!(tan, c"tan", f64, tan);
unary!(asin, c"asin", f64, asin);
unary!(acos, c"acos", f64, acos);
unary!(atan, c"atan", f64, atan);
unary!(sinh, c"sinh", f64, sinh);
unary!(cosh, c"cosh", f64, cosh);
unary!(tanh, c"tanh", f64, tanh);
unary!(asinh, c"asinh", f64, asinh);
unary!(exp, c"exp", f64, exp);
unary!(ln, c"log", f64, ln);
unary!(log2, c"log2", f64, log2);
unary!(log10, c"log10", f64, log10);
unary!(cbrt, c"cbrt", f64, cbrt);
// Math.Atan2(y, x)
binary!(atan2, c"atan2", f64, atan2);
// Math.Pow(x, y)
binary!(pow, c"pow", f64, powf);

// MathF.*
unary!(sin_f32, c"sinf", f32, sin);
unary!(cos_f32, c"cosf", f32, cos);
unary!(tan_f32, c"tanf", f32, tan);
unary!(asin_f32, c"asinf", f32, asin);
unary!(acos_f32, c"acosf", f32, acos);
unary!(atan_f32, c"atanf", f32, atan);
unary!(exp_f32, c"expf", f32, exp);
unary!(ln_f32, c"logf", f32, ln);
unary!(log2_f32, c"log2f", f32, log2);
unary!(log10_f32, c"log10f", f32, log10);
unary!(cbrt_f32, c"cbrtf", f32, cbrt);
// MathF.Atan2(y, x)
binary!(atan2_f32, c"atan2f", f32, atan2);
// MathF.Pow(x, y)
binary!(pow_f32, c"powf", f32, powf);

/// `Math.SinCos(x)`: .NET computes the two separately on Windows.
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    (sin(x), cos(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // A sanity check of the wiring only: the two runtimes legitimately differ in the last bits (pow by
    // several units in the last place on the GNU toolchain), which is why this module exists.
    fn functions_agree_with_std_closely() {
        for step in 1..2000 {
            let x = step as f64 * 0.001;
            for (ours, theirs) in [
                (sin(x), x.sin()),
                (cos(x), x.cos()),
                (exp(x), x.exp()),
                (ln(x), x.ln()),
                (pow(x, 2.4), x.powf(2.4)),
                (atan2(x, 0.7), x.atan2(0.7)),
                (asin(x / 2.0), (x / 2.0).asin()),
            ] {
                assert!((ours - theirs).abs() <= theirs.abs() * 1e-13, "x = {x}: {ours} against {theirs}");
            }
            let f = x as f32;
            assert!((pow_f32(f, 2.4) - f.powf(2.4)).abs() <= f.powf(2.4).abs() * 1e-5, "x = {f}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_windows_runtime_is_found() {
        for name in [c"sin", c"pow", c"atan2", c"powf", c"logf", c"cbrt", c"log2"] {
            assert!(!ucrt::address(name).is_null(), "{name:?}");
        }
    }
}
