//! Run-time choice between the baseline build of a hot loop and a build of the same Rust code for
//! processors with AVX2, BMI and LZCNT. No C# file corresponds to it: the C# asks `Avx2.IsSupported`
//! and has hand-written intrinsics; here the compiler vectorises one scalar statement of each loop,
//! so both builds compute the same integers and the result does not depend on the processor.
//!
//! This is the only place in the library with `unsafe`: calling a `#[target_feature]` function
//! needs a runtime feature check.

// On other architectures nothing asks for the fast builds outside the tests.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::sync::atomic::{AtomicU8, Ordering};

const UNKNOWN: u8 = 0;
const BASELINE: u8 = 1;
const FAST: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);

#[cfg(target_arch = "x86_64")]
fn detect() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> bool {
    false
}

/// True when the processor has every feature the fast builds are compiled for. Never true on
/// another architecture than x86-64.
#[inline]
pub(crate) fn fast_path_available() -> bool {
    match STATE.load(Ordering::Relaxed) {
        FAST => true,
        BASELINE => false,
        _ => {
            let fast = detect();
            STATE.store(if fast { FAST } else { BASELINE }, Ordering::Relaxed);
            fast
        }
    }
}

/// Test hook: `false` forces the baseline builds, `true` returns to what the processor supports.
#[cfg(test)]
pub(crate) fn set_fast_path_enabled(enabled: bool) {
    STATE.store(
        if enabled && detect() { FAST } else { BASELINE },
        Ordering::Relaxed,
    );
}

/// Defines `$name` as a function that runs `$body` (an `#[inline(always)]` function with the same
/// parameters) either as compiled for the baseline or as compiled for AVX2 + BMI + LZCNT.
macro_rules! multiversion {
    ($(#[$meta:meta])* $vis:vis fn $name:ident = $body:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)?) => {
        $(#[$meta])*
        #[allow(unsafe_code, clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                #[allow(clippy::too_many_arguments)]
                fn fast($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if $crate::internal::cpu::fast_path_available() {
                    // SAFETY: `fast_path_available` returned true, so the processor has every
                    // feature `fast` is compiled for. `fast` is otherwise the same safe code.
                    return unsafe { fast($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

pub(crate) use multiversion;
