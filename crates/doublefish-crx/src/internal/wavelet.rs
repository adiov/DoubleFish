//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/Internal/Wavelet.cs.
//!
//! Inverse reversible 5/3 wavelet (integer lifting, whole-sample symmetric extension), one line at a
//! time. With low-pass values L[i] and high-pass values H[i] of a line of n samples:
//!
//! ```text
//! even[i] = L[i] - ((H[i-1] + H[i] + 2) >> 2)        H[-1] = H[0], H[n/2] = H[n/2 - 1]
//! odd[i]  = H[i] + ((even[i] + even[i+1]) >> 1)      even[(n+1)/2] = even[(n+1)/2 - 1]
//! ```
//!
//! The vertical direction uses the same two steps on whole lines.
//!
//! The C# has a Vector256 / AVX2 branch and a scalar branch for every kernel; both compute the same
//! wrapping 32-bit integers per element. This port states the scalar meaning once, over slices, in a
//! form the compiler vectorises itself; the result does not depend on the vector width. Every kernel
//! exists in two builds of that one statement (see `cpu`).

#![allow(clippy::needless_range_loop)] // the indexed loops mirror the C# and vectorise as written

use super::cpu::multiversion;

multiversion! {
    /// Rebuilds one line of `width` samples from ceil(width/2) low and floor(width/2) high values.
    /// `high_guarded` is the high line with one guard value in front and one behind (the C# pointer
    /// `high` is `high_guarded[1..]`); the two guard values must mirror the edge values. `tmp` needs
    /// ceil(width/2) + 1 values.
    pub(crate) fn horizontal_inverse = horizontal_inverse_body(low: &[i32], high_guarded: &[i32], dst: &mut [i32], width: usize, tmp: &mut [i32])
}
multiversion! {
    /// First output line: even0 = low0 - ((high0 + 1) >> 1).
    pub(crate) fn vertical_first = vertical_first_body(low: &[i32], high: &[i32], even: &mut [i32], n: usize)
}
multiversion! {
    /// A middle step: evenCur = low - ((highPrev + highCur + 2) >> 2), odd = highPrev + ((evenPrev + evenCur) >> 1).
    pub(crate) fn vertical_step = vertical_step_body(low: &[i32], high_prev: &[i32], high_cur: &[i32], even_prev: &[i32], even_cur: &mut [i32], odd: &mut [i32], n: usize)
}
multiversion! {
    /// The last step of an odd number of lines: evenCur = low - ((highPrev + 1) >> 1), odd as in the middle step.
    pub(crate) fn vertical_last_odd = vertical_last_odd_body(low: &[i32], high_prev: &[i32], even_prev: &[i32], even_cur: &mut [i32], odd: &mut [i32], n: usize)
}
multiversion! {
    /// The last line of an even number of lines: odd = high + even.
    pub(crate) fn vertical_last_even = vertical_last_even_body(high: &[i32], even: &[i32], odd: &mut [i32], n: usize)
}
multiversion! {
    /// Stores the low 16 bits of every value (the same truncation as a C cast to int16).
    pub(crate) fn narrow = narrow_body(src: &[i32], dst: &mut [i16], n: usize)
}

/// Rebuilds one line of `width` samples from ceil(width/2) low and floor(width/2) high values.
/// `high_guarded` is the high line with one guard value in front and one behind (the C# pointer
/// `high` is `high_guarded[1..]`); the two guard values must mirror the edge values. `tmp` needs
/// ceil(width/2) + 1 values.
#[inline(always)]
fn horizontal_inverse_body(
    low: &[i32],
    high_guarded: &[i32],
    dst: &mut [i32],
    width: usize,
    tmp: &mut [i32],
) {
    if width <= 1 {
        if width == 1 {
            dst[0] = low[0];
        }
        return;
    }
    let n_low = (width + 1) >> 1;
    let n_high = width >> 1;

    // Step 1: even samples. high[i - 1] is high_guarded[i], high[i] is high_guarded[i + 1].
    {
        let low = &low[..n_low];
        let h0 = &high_guarded[..n_low];
        let h1 = &high_guarded[1..n_low + 1];
        let even = &mut tmp[..n_low];
        for i in 0..n_low {
            even[i] = low[i].wrapping_sub(h0[i].wrapping_add(h1[i]).wrapping_add(2) >> 2);
        }
    }
    tmp[n_low] = tmp[n_low - 1];

    // Step 2: odd samples, interleaved with the even ones.
    {
        let e0 = &tmp[..n_high];
        let e1 = &tmp[1..n_high + 1];
        let high = &high_guarded[1..n_high + 1];
        let pairs = dst[..2 * n_high].as_chunks_mut::<2>().0.iter_mut();
        for (((pair, &e), &next), &h) in pairs.zip(e0).zip(e1).zip(high) {
            *pair = [e, h.wrapping_add(e.wrapping_add(next) >> 1)];
        }
    }
    if (width & 1) != 0 {
        dst[width - 1] = tmp[n_low - 1];
    }
}

/// First output line: even0 = low0 - ((high0 + 1) >> 1).
#[inline(always)]
fn vertical_first_body(low: &[i32], high: &[i32], even: &mut [i32], n: usize) {
    let (low, high, even) = (&low[..n], &high[..n], &mut even[..n]);
    for i in 0..n {
        even[i] = low[i].wrapping_sub(high[i].wrapping_add(1) >> 1);
    }
}

/// A middle step: evenCur = low - ((highPrev + highCur + 2) >> 2), odd = highPrev + ((evenPrev + evenCur) >> 1).
#[inline(always)]
fn vertical_step_body(
    low: &[i32],
    high_prev: &[i32],
    high_cur: &[i32],
    even_prev: &[i32],
    even_cur: &mut [i32],
    odd: &mut [i32],
    n: usize,
) {
    let (low, high_prev, high_cur, even_prev) =
        (&low[..n], &high_prev[..n], &high_cur[..n], &even_prev[..n]);
    let (even_cur, odd) = (&mut even_cur[..n], &mut odd[..n]);
    for i in 0..n {
        let e = low[i].wrapping_sub(high_prev[i].wrapping_add(high_cur[i]).wrapping_add(2) >> 2);
        even_cur[i] = e;
        odd[i] = high_prev[i].wrapping_add(even_prev[i].wrapping_add(e) >> 1);
    }
}

/// The last step of an odd number of lines: evenCur = low - ((highPrev + 1) >> 1), odd as in the middle step.
#[inline(always)]
fn vertical_last_odd_body(
    low: &[i32],
    high_prev: &[i32],
    even_prev: &[i32],
    even_cur: &mut [i32],
    odd: &mut [i32],
    n: usize,
) {
    let (low, high_prev, even_prev) = (&low[..n], &high_prev[..n], &even_prev[..n]);
    let (even_cur, odd) = (&mut even_cur[..n], &mut odd[..n]);
    for i in 0..n {
        let e = low[i].wrapping_sub(high_prev[i].wrapping_add(1) >> 1);
        even_cur[i] = e;
        odd[i] = high_prev[i].wrapping_add(even_prev[i].wrapping_add(e) >> 1);
    }
}

/// The last line of an even number of lines: odd = high + even.
#[inline(always)]
fn vertical_last_even_body(high: &[i32], even: &[i32], odd: &mut [i32], n: usize) {
    let (high, even, odd) = (&high[..n], &even[..n], &mut odd[..n]);
    for i in 0..n {
        odd[i] = high[i].wrapping_add(even[i]);
    }
}

/// Stores the low 16 bits of every value (the same truncation as a C cast to int16).
#[inline(always)]
fn narrow_body(src: &[i32], dst: &mut [i16], n: usize) {
    let (src, dst) = (&src[..n], &mut dst[..n]);
    for i in 0..n {
        dst[i] = src[i] as i16;
    }
}

#[inline(always)]
pub(crate) fn clamp(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}
