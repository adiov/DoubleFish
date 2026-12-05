//! Pieces of the .NET base library whose exact behaviour the C# module
//! (modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer) relies on: `Math.Min` / `Math.Max` / `Math.Clamp`
//! with their NaN rules, `Array.Sort` (introsort, which is not stable: the order of equal keys is part of the
//! result), the C runtime math functions and the invariant-culture number formats.

use std::cmp::Ordering;

/// The C runtime math functions that `Math.Sin`, `MathF.Log` etc. call in .NET.
///
/// PORTING.md asks for the `f64` methods of std. On Windows that is not enough for this module: std (GNU
/// toolchain) takes these functions from the MinGW runtime, whose results differ from the Universal C Runtime
/// that .NET calls in the last bit for some arguments, and one such bit in a keypoint position moves the
/// analysed path by about 1e-9 degrees (measured against the C# tool). So on Windows the functions are taken
/// from `ucrtbase.dll`, the library .NET itself uses, loaded at run time; when that is not possible, and on
/// every other system, the std methods are used.
pub(crate) mod cmath {
    #[cfg(windows)]
    mod ucrt {
        use std::ffi::c_void;
        use std::sync::OnceLock;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        }

        pub struct Functions {
            pub sin: unsafe extern "C" fn(f64) -> f64,
            pub cos: unsafe extern "C" fn(f64) -> f64,
            pub asin: unsafe extern "C" fn(f64) -> f64,
            pub acos: unsafe extern "C" fn(f64) -> f64,
            pub atan2: unsafe extern "C" fn(f64, f64) -> f64,
            pub exp: unsafe extern "C" fn(f64) -> f64,
            pub log: unsafe extern "C" fn(f64) -> f64,
            pub logf: unsafe extern "C" fn(f32) -> f32,
        }

        fn load() -> Option<Functions> {
            // SAFETY: both names are NUL-terminated; ucrtbase.dll is a system library that stays loaded. Each
            // address returned for a name is that C function, whose signature is the one it is transmuted to.
            unsafe {
                let module = LoadLibraryA(c"ucrtbase.dll".as_ptr().cast());
                if module.is_null() {
                    return None;
                }

                let find = |name: &std::ffi::CStr| -> Option<*mut c_void> {
                    let address = GetProcAddress(module, name.as_ptr().cast());
                    (!address.is_null()).then_some(address)
                };
                Some(Functions {
                    sin: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"sin")?,
                    ),
                    cos: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"cos")?,
                    ),
                    asin: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"asin")?,
                    ),
                    acos: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"acos")?,
                    ),
                    atan2: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64, f64) -> f64>(
                        find(c"atan2")?,
                    ),
                    exp: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"exp")?,
                    ),
                    log: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> f64>(
                        find(c"log")?,
                    ),
                    logf: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f32) -> f32>(
                        find(c"logf")?,
                    ),
                })
            }
        }

        pub fn functions() -> Option<&'static Functions> {
            static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
            FUNCTIONS.get_or_init(load).as_ref()
        }
    }

    macro_rules! runtime_function {
        ($name:ident, $field:ident, $std:ident, $type:ty) => {
            #[inline]
            pub fn $name(x: $type) -> $type {
                #[cfg(windows)]
                if let Some(functions) = ucrt::functions() {
                    // SAFETY: a C math function of one floating-point argument, see `ucrt::load`.
                    return unsafe { (functions.$field)(x) };
                }

                x.$std()
            }
        };
    }

    runtime_function!(sin, sin, sin, f64);
    runtime_function!(cos, cos, cos, f64);
    runtime_function!(asin, asin, asin, f64);
    runtime_function!(acos, acos, acos, f64);
    runtime_function!(exp, exp, exp, f64);
    runtime_function!(ln, log, ln, f64);
    runtime_function!(ln_f32, logf, ln, f32);

    #[inline]
    pub fn atan2(y: f64, x: f64) -> f64 {
        #[cfg(windows)]
        if let Some(functions) = ucrt::functions() {
            // SAFETY: the C function atan2(y, x), see `ucrt::load`.
            return unsafe { (functions.atan2)(y, x) };
        }

        y.atan2(x)
    }

    /// True when the functions above are the ones .NET uses on this system.
    #[cfg(test)]
    pub fn uses_dotnet_runtime_functions() -> bool {
        #[cfg(windows)]
        return ucrt::functions().is_some();
        #[cfg(not(windows))]
        false
    }
}

/// `Math.Max(double, double)`: NaN if either is NaN; +0 for (-0, +0).
#[inline]
pub(crate) fn max_f64(a: f64, b: f64) -> f64 {
    if a != b {
        if !a.is_nan() {
            return if b < a { a } else { b };
        }

        return a;
    }

    if b.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `Math.Min(double, double)`: NaN if either is NaN; -0 for (-0, +0).
#[inline]
pub(crate) fn min_f64(a: f64, b: f64) -> f64 {
    if a != b {
        if !a.is_nan() {
            return if a < b { a } else { b };
        }

        return a;
    }

    if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `Math.Max(float, float)`.
#[inline]
pub(crate) fn max_f32(a: f32, b: f32) -> f32 {
    if a != b {
        if !a.is_nan() {
            return if b < a { a } else { b };
        }

        return a;
    }

    if b.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `Math.Clamp(double, double, double)` (NaN stays NaN).
#[inline]
pub(crate) fn clamp_f64(value: f64, min: f64, max: f64) -> f64 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// `Math.Clamp(float, float, float)`.
#[inline]
pub(crate) fn clamp_f32(value: f32, min: f32, max: f32) -> f32 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// `float.CompareTo`: NaN is smaller than everything and equal to itself.
#[inline]
pub(crate) fn compare_f32(a: f32, b: f32) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else if a == b {
        Ordering::Equal
    } else if a.is_nan() {
        if b.is_nan() {
            Ordering::Equal
        } else {
            Ordering::Less
        }
    } else {
        Ordering::Greater
    }
}

/// `double.CompareTo`.
#[inline]
pub(crate) fn compare_f64(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else if a == b {
        Ordering::Equal
    } else if a.is_nan() {
        if b.is_nan() {
            Ordering::Equal
        } else {
            Ordering::Less
        }
    } else {
        Ordering::Greater
    }
}

/// `Array.Sort(float[])`: ascending, NaN first. Equal keys are indistinguishable, so any correct sort gives the
/// same array.
pub(crate) fn sort_f32(values: &mut [f32]) {
    values.sort_unstable_by(|a, b| compare_f32(*a, *b));
}

/// `List<double>.Sort()`.
pub(crate) fn sort_f64(values: &mut [f64]) {
    values.sort_unstable_by(|a, b| compare_f64(*a, *b));
}

/// `Array.Sort(T[], Comparison<T>)` of .NET 5 and later (`ArraySortHelper<T>.IntrospectiveSort`): insertion sort
/// up to 16 elements, median-of-three quicksort above, heapsort beyond the depth limit. Not stable; ported step
/// by step because the order it leaves equal keys in decides which elements fall into a range of the result.
pub(crate) fn intro_sort_by<T: Copy>(keys: &mut [T], compare: &impl Fn(&T, &T) -> Ordering) {
    if keys.len() > 1 {
        let depth_limit = 2 * ((keys.len() as u32).ilog2() + 1);
        intro_sort(keys, depth_limit, compare);
    }
}

fn swap_if_greater<T: Copy>(
    keys: &mut [T],
    compare: &impl Fn(&T, &T) -> Ordering,
    i: usize,
    j: usize,
) {
    if compare(&keys[i], &keys[j]) == Ordering::Greater {
        keys.swap(i, j);
    }
}

fn intro_sort<T: Copy>(
    keys: &mut [T],
    mut depth_limit: u32,
    compare: &impl Fn(&T, &T) -> Ordering,
) {
    let mut partition_size = keys.len();
    while partition_size > 1 {
        if partition_size <= 16 {
            if partition_size == 2 {
                swap_if_greater(keys, compare, 0, 1);
                return;
            }

            if partition_size == 3 {
                swap_if_greater(keys, compare, 0, 1);
                swap_if_greater(keys, compare, 0, 2);
                swap_if_greater(keys, compare, 1, 2);
                return;
            }

            insertion_sort(&mut keys[..partition_size], compare);
            return;
        }

        if depth_limit == 0 {
            heap_sort(&mut keys[..partition_size], compare);
            return;
        }

        depth_limit -= 1;
        let p = pick_pivot_and_partition(&mut keys[..partition_size], compare);
        intro_sort(&mut keys[p + 1..partition_size], depth_limit, compare);
        partition_size = p;
    }
}

fn pick_pivot_and_partition<T: Copy>(
    keys: &mut [T],
    compare: &impl Fn(&T, &T) -> Ordering,
) -> usize {
    let hi = keys.len() - 1;
    let middle = hi >> 1;
    swap_if_greater(keys, compare, 0, middle);
    swap_if_greater(keys, compare, 0, hi);
    swap_if_greater(keys, compare, middle, hi);
    let pivot = keys[middle];
    keys.swap(middle, hi - 1);
    let mut left = 0usize;
    let mut right = hi - 1;
    while left < right {
        loop {
            left += 1;
            if compare(&keys[left], &pivot) != Ordering::Less {
                break;
            }
        }

        loop {
            right -= 1;
            if compare(&pivot, &keys[right]) != Ordering::Less {
                break;
            }
        }

        if left >= right {
            break;
        }

        keys.swap(left, right);
    }

    if left != hi - 1 {
        keys.swap(left, hi - 1);
    }

    left
}

fn heap_sort<T: Copy>(keys: &mut [T], compare: &impl Fn(&T, &T) -> Ordering) {
    let n = keys.len();
    let mut i = n >> 1;
    while i >= 1 {
        down_heap(keys, i, n, compare);
        i -= 1;
    }

    let mut i = n;
    while i > 1 {
        keys.swap(0, i - 1);
        down_heap(keys, 1, i - 1, compare);
        i -= 1;
    }
}

fn down_heap<T: Copy>(
    keys: &mut [T],
    mut i: usize,
    n: usize,
    compare: &impl Fn(&T, &T) -> Ordering,
) {
    let d = keys[i - 1];
    while i <= n >> 1 {
        let mut child = 2 * i;
        if child < n && compare(&keys[child - 1], &keys[child]) == Ordering::Less {
            child += 1;
        }

        if compare(&d, &keys[child - 1]) != Ordering::Less {
            break;
        }

        keys[i - 1] = keys[child - 1];
        i = child;
    }

    keys[i - 1] = d;
}

fn insertion_sort<T: Copy>(keys: &mut [T], compare: &impl Fn(&T, &T) -> Ordering) {
    for i in 0..keys.len() - 1 {
        let t = keys[i + 1];
        let mut j = i as isize;
        while j >= 0 && compare(&t, &keys[j as usize]) == Ordering::Less {
            keys[j as usize + 1] = keys[j as usize];
            j -= 1;
        }

        keys[(j + 1) as usize] = t;
    }
}

/// `double.ToString("R", CultureInfo.InvariantCulture)` of .NET Core 3.0 and later: the shortest digits that
/// round-trip; scientific notation ("1E-05", "1.5E+20") when the decimal exponent is below -4 or at least 15.
pub fn format_r(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }

    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    // Rust's `{:e}` gives the shortest round-trip digits as d.ddde<exp>.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let mut text = String::new();
    if value < 0.0 {
        text.push('-');
    }

    if !(-4..15).contains(&exponent) {
        text.push_str(&digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }

        text.push('E');
        text.push(if exponent < 0 { '-' } else { '+' });
        text.push_str(&format!("{:02}", exponent.abs()));
    } else if exponent < 0 {
        text.push_str("0.");
        for _ in 0..(-exponent - 1) {
            text.push('0');
        }

        text.push_str(&digits);
    } else {
        let whole = exponent as usize + 1;
        if digits.len() <= whole {
            text.push_str(&digits);
            for _ in digits.len()..whole {
                text.push('0');
            }
        } else {
            text.push_str(&digits[..whole]);
            text.push('.');
            text.push_str(&digits[whole..]);
        }
    }

    text
}

/// `double.ToString("F<decimals>", CultureInfo.InvariantCulture)` of .NET Core 3.0 and later: the exact decimal
/// expansion, correctly rounded, an exact tie going to the even digit (measured on .NET 10: 0.125 -> "0.12",
/// 2.5 -> "2", 3.5 -> "4"). That is what Rust's `{:.N}` does; only the names of the non-finite values differ.
pub fn format_fixed(value: f64, decimals: usize) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }

    format!("{:.*}", decimals, value)
}

/// `double.ToString("G<precision>", CultureInfo.InvariantCulture)`: `precision` significant digits (correctly
/// rounded), trailing zeros dropped, scientific notation when the decimal exponent is below -4 or not below
/// `precision`.
pub fn format_general(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }

    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    let scientific = format!("{:.*e}", precision.max(1) - 1, value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let all: String = mantissa.chars().filter(|c| *c != '.').collect();
    let digits = match all.trim_end_matches('0') {
        "" => "0",
        trimmed => trimmed,
    };
    let sign = if value < 0.0 { "-" } else { "" };
    format!(
        "{sign}{}",
        layout_digits(
            digits,
            exponent,
            exponent < -4 || exponent >= precision as i32
        )
    )
}

/// Lays out significant digits d1 d2 ... with the decimal exponent of d1, plain or as "d.dddE+xx".
fn layout_digits(digits: &str, exponent: i32, scientific: bool) -> String {
    let mut text = String::new();
    if scientific {
        text.push_str(&digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }

        text.push('E');
        text.push(if exponent < 0 { '-' } else { '+' });
        text.push_str(&format!("{:02}", exponent.abs()));
    } else if exponent < 0 {
        text.push_str("0.");
        for _ in 0..(-exponent - 1) {
            text.push('0');
        }

        text.push_str(digits);
    } else {
        let whole = exponent as usize + 1;
        if digits.len() <= whole {
            text.push_str(digits);
            for _ in digits.len()..whole {
                text.push('0');
            }
        } else {
            text.push_str(&digits[..whole]);
            text.push('.');
            text.push_str(&digits[whole..]);
        }
    }

    text
}

/// `int.TryParse(text, NumberStyles.None, InvariantCulture, out value)`: decimal digits only.
pub(crate) fn parse_digits_i32(text: &str) -> Option<i32> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    text.parse::<i32>().ok()
}

/// `long.TryParse(text, NumberStyles.None, InvariantCulture, out value)`.
pub(crate) fn parse_digits_i64(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    text.parse::<i64>().ok()
}

/// `double.TryParse(text, NumberStyles.Float, InvariantCulture, out value)` for the texts a trajectory file can
/// hold: optional sign, digits with an optional decimal point, optional exponent; the names of the non-finite
/// values parse too (the callers refuse them afterwards).
pub(crate) fn parse_float(text: &str) -> Option<f64> {
    let text = text.trim();
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let lower = body.to_ascii_lowercase();
    if lower == "nan" || lower == "infinity" {
        return text.parse::<f64>().ok();
    }

    if body.is_empty()
        || !body
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        return None;
    }

    text.parse::<f64>().ok()
}
