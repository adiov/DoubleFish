//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/Internal/EntropyDecoder.cs.
//!
//! The entropy layer in this file (line models, code-length adaptation, run tables, quantiser-parameter
//! coding) implements the CRX bit stream as it is defined by the open implementation in LibRaw
//! (src/decoders/crx.cpp, Copyright (C) 2018-2019 Alexey Danilchenko, Copyright (C) 2019 Alex Tutubalin,
//! LibRaw LLC; LGPL 2.1 or CDDL 1.0). The code is a new implementation with its own bit reader and
//! data flow, but its control flow follows that source closely enough to be treated as a derivative work:
//! this file is offered under the GNU Lesser General Public License version 2.1. See README.md, "Licence".
//!
//! Where the C# uses raw pointers, this port uses slices: every access is bounds checked, the bit
//! reader reads through `slice::first_chunk`. All sample arithmetic wraps, as unchecked C# does.

use super::cpu::multiversion;
use crate::cancellation::CancellationToken;
use crate::crx_types::CrxError;

/// Failures inside the plane pipeline. Small on purpose: it travels through the hot loops by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeError {
    /// A sub-band bit stream ended before its last coefficient.
    Exhausted,
    /// A run length exceeds the line.
    Run,
    /// A sub-band was read beyond its last row (internal error).
    BeyondLastRow,
    /// The caller's token was cancelled.
    Canceled,
    /// Another worker of the same decode failed and this one stopped because of it.
    Aborted,
}

impl DecodeError {
    pub fn is_cancellation(self) -> bool {
        matches!(self, DecodeError::Canceled | DecodeError::Aborted)
    }
}

impl From<DecodeError> for CrxError {
    fn from(e: DecodeError) -> CrxError {
        match e {
            DecodeError::Exhausted => CrxError::Format(
                "A sub-band bit stream ended before its last coefficient: the frame is truncated or corrupt.".to_string(),
            ),
            DecodeError::Run => CrxError::Format("A run length exceeds the line: the frame is corrupt.".to_string()),
            DecodeError::BeyondLastRow => {
                CrxError::Format("Internal error: a sub-band was read beyond its last row.".to_string())
            }
            DecodeError::Canceled | DecodeError::Aborted => CrxError::Canceled,
        }
    }
}

type Res<T> = Result<T, DecodeError>;

/// State of one sub-band's bit stream and of its line-adaptive Golomb-Rice coder.
#[derive(Clone, Debug, Default)]
pub(crate) struct BandState {
    // Bit reader: `buf` holds the next bits left-aligned, `cnt` of them are accounted for, `pos` is the
    // first byte (index into the padded sample) not yet counted. Reads never go beyond `hard_end` + 8,
    // which lies inside the padded sample.
    pub buf: u64,
    pub cnt: i32,
    pub pos: usize,
    /// End of the band's used bytes.
    pub limit: usize,
    /// `limit` + 8: the furthest position `pos` may legitimately reach.
    pub hard_end: usize,

    pub width: usize,
    pub height: usize,
    pub row: usize,
    pub k: i32,
    pub s: i32,
    /// Predictive mode (the LL band of planes flagged "supports partial").
    pub median: bool,
    /// Band without data: all coefficients are zero.
    pub empty: bool,

    /// Two context lines of `width` + 2 values (one guard value at each end).
    pub line_a: Vec<i32>,
    pub line_b: Vec<i32>,
    /// Per-column code-length memory for the non-predictive mode.
    pub kbuf: Vec<i32>,
    /// Dequantised row at [1..=width]; [0] and [width + 1] mirror the edge values.
    pub out: Vec<i32>,

    pub q_base: i32,
    pub q_mult: u32,
    /// Columns per quantiser entry = 1 << `q_shift`.
    pub q_shift: u32,
    /// Wavelet level whose quantiser steps this band uses.
    pub q_level: usize,
    pub q_width: usize,
    pub q_height: usize,
}

const ESCAPE_ZEROS: u32 = 41;
const ESCAPE_BITS: u32 = 21;

static RUN_STEP: [u16; 32] = [
    1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8, 0x10, 0x10, 0x20, 0x20, 0x40, 0x40, 0x80, 0x80,
    0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000, 0x8000,
];

static RUN_BITS: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// The MSB-first bit reader, held in locals while a line is decoded.
struct Bits<'a> {
    data: &'a [u8],
    buf: u64,
    cnt: i32,
    pos: usize,
    hard_end: usize,
}

impl Bits<'_> {
    #[inline(always)]
    fn refill(&mut self) -> Res<()> {
        if self.pos > self.hard_end {
            return Err(DecodeError::Exhausted);
        }
        // The padded sample always holds these eight bytes; a caller that passes less gets the same
        // error instead of a read outside the buffer.
        let Some(bytes) = self
            .data
            .get(self.pos..)
            .and_then(|rest| rest.first_chunk::<8>())
        else {
            return Err(DecodeError::Exhausted);
        };
        self.buf |= u64::from_be_bytes(*bytes).wrapping_shr(self.cnt as u32);
        self.pos = self.pos.wrapping_add(((63 - self.cnt) >> 3) as usize);
        self.cnt |= 56;
        Ok(())
    }

    /// Consumes one bit and returns it (the C# reads the sign of the buffer and shifts).
    #[inline(always)]
    fn flag(&mut self) -> bool {
        let flag = (self.buf as i64) < 0;
        self.buf <<= 1;
        self.cnt -= 1;
        flag
    }

    /// Slow path: a zero run of 41 or more bits, followed by a literal of `literal_bits` bits.
    /// As in the C#, the reader state goes in and comes back by value, so that the hot loops can
    /// keep it in registers.
    #[inline(always)]
    fn read_escape(&mut self, literal_bits: u32) -> Res<u32> {
        let escape = read_escape(
            self.data,
            self.buf,
            self.cnt,
            self.pos,
            self.hard_end,
            literal_bits,
        )?;
        self.buf = escape.buf;
        self.cnt = escape.cnt;
        self.pos = escape.pos;
        Ok(escape.code)
    }
    /// Reads one Golomb-Rice symbol with parameter k (0..15).
    #[inline(always)]
    fn read_code(&mut self, k: i32) -> Res<u32> {
        self.refill()?;
        let z = self.buf.leading_zeros();
        if z < ESCAPE_ZEROS {
            // z + 1 + k <= 41 + 15 = 56 bits, all present after the refill.
            let k = (k & 31) as u32;
            self.buf <<= z + 1;
            let code = (z << k) | ((self.buf >> 1) >> (63 - k)) as u32;
            self.buf <<= k;
            self.cnt -= (z + 1 + k) as i32;
            return Ok(code);
        }
        self.read_escape(ESCAPE_BITS)
    }

    #[inline(always)]
    fn read_qp(&mut self, k: i32) -> Res<u32> {
        self.refill()?;
        let z = self.buf.leading_zeros();
        if z < 23 {
            let k = (k & 31) as u32;
            self.buf <<= z + 1;
            let code = (z << k) | ((self.buf >> 1) >> (63 - k)) as u32;
            self.buf <<= k;
            self.cnt -= (z + 1 + k) as i32;
            return Ok(code);
        }
        self.read_escape(8)
    }

    /// Reads a run length after its first flag bit was seen set. At most 1 + 33 + 15 bits are used,
    /// which the caller's refill guarantees. `remaining` is the space left in the line.
    ///
    /// The run reader consumes the terminating zero bit of the unary part itself; the callers consume
    /// only the first flag bit. Layout of a run: flag 1, then for every further 1 bit the run grows by
    /// RUN_STEP[s] and s rises, a 0 bit ends the unary part, RUN_BITS[s] literal bits follow.
    #[inline(always)]
    fn read_run(&mut self, s: &mut i32, remaining: i32) -> Res<i32> {
        let mut n: i32 = 1;
        while (self.buf as i64) < 0 {
            self.buf <<= 1;
            self.cnt -= 1;
            n += RUN_STEP[(*s & 31) as usize] as i32;
            if n > remaining {
                return Ok(remaining);
            }
            if *s < 31 {
                *s += 1;
            }
            if n == remaining {
                return Ok(n);
            }
        }
        self.buf <<= 1;
        self.cnt -= 1;
        if n < remaining {
            let bits = RUN_BITS[(*s & 31) as usize] as u32;
            if bits != 0 {
                n += (self.buf >> (64 - bits)) as i32;
                self.buf <<= bits;
                self.cnt -= bits as i32;
            }
            if *s > 0 {
                *s -= 1;
            }
            if n > remaining {
                return Err(DecodeError::Run);
            }
        }
        Ok(n)
    }
}

struct Escape {
    buf: u64,
    cnt: i32,
    pos: usize,
    code: u32,
}

#[cold]
#[inline(never)]
fn read_escape(
    data: &[u8],
    buf: u64,
    cnt: i32,
    pos: usize,
    hard_end: usize,
    literal_bits: u32,
) -> Res<Escape> {
    let mut bits = Bits {
        data,
        buf,
        cnt,
        pos,
        hard_end,
    };
    // Skip zero bits until the terminating one bit.
    loop {
        bits.refill()?;
        let z = bits.buf.leading_zeros() as i32;
        if z < bits.cnt {
            bits.buf = bits.buf.wrapping_shl((z + 1) as u32);
            bits.cnt -= z + 1;
            break;
        }
        bits.buf = 0;
        bits.cnt = 0;
    }
    bits.refill()?;
    let code = (bits.buf >> (64 - literal_bits)) as u32;
    bits.buf <<= literal_bits;
    bits.cnt -= literal_bits as i32;
    Ok(Escape {
        buf: bits.buf,
        cnt: bits.cnt,
        pos: bits.pos,
        code,
    })
}

#[inline(always)]
fn signed(code: u32) -> i32 {
    ((code & 1) as i32).wrapping_neg() ^ (code >> 1) as i32
}

/// Absolute value without the overflow trap of `Math.Abs`.
#[inline(always)]
fn abs(v: i32) -> u32 {
    (v ^ (v >> 31)).wrapping_sub(v >> 31) as u32
}

/// Predictor choice without branches: selector 0 or 1 gives a, 2 gives b, 3 gives c.
#[inline(always)]
fn select(sel: i32, a: i32, b: i32, c: i32) -> i32 {
    let x = b ^ ((b ^ c) & (sel & 1).wrapping_neg());
    a ^ ((a ^ x) & (sel >> 1).wrapping_neg())
}

/// Code-length update of the plain model: follow the line above when it is clearly larger.
#[inline(always)]
fn adapt_k(k: i32, above: i32) -> i32 {
    let capped = if k < 15 { k } else { 15 };
    if above.wrapping_sub(k) > 1 {
        k + 1
    } else {
        capped
    }
}

#[inline(always)]
fn next_k(k: i32, code: u32) -> i32 {
    let shift = (k & 31) as u32;
    let t = code >> shift;
    k - (code < ((1u32 << shift) >> 1)) as i32 + (t > 2) as i32 + (t > 5) as i32
}

#[inline(always)]
fn next_k_capped(k: i32, code: u32, cap: i32) -> i32 {
    let n = next_k(k, code);
    if n < cap {
        n
    } else {
        cap
    }
}

multiversion! {
    /// Decodes the next line of the band into one of its two context buffers (values at [1..=width]).
    /// Row r lands in `line_a` when r is odd and in `line_b` when r is even.
    pub(crate) fn decode_line = decode_line_body(b: &mut BandState, data: &[u8]) -> Res<()>
}

#[inline(always)]
fn decode_line_body(b: &mut BandState, data: &[u8]) -> Res<()> {
    let mut bits = Bits {
        data,
        buf: b.buf,
        cnt: b.cnt,
        pos: b.pos,
        hard_end: b.hard_end,
    };
    let w = b.width;
    let (prev, cur): (&[i32], &mut [i32]) = if (b.row & 1) != 0 {
        (&b.line_b, &mut b.line_a)
    } else {
        (&b.line_a, &mut b.line_b)
    };
    let prev = &prev[..w + 2];
    let cur = &mut cur[..w + 2];

    let (k, s) = if b.median {
        if b.row == 0 {
            top_line_predictive(&mut bits, cur, w)?
        } else {
            line_predictive(&mut bits, prev, cur, w, b.k, b.s)?
        }
    } else if b.row == 0 {
        top_line_plain(&mut bits, cur, &mut b.kbuf[..w + 2], w)?
    } else {
        line_plain(&mut bits, prev, cur, &mut b.kbuf[..w + 2], w, b.k, b.s)?
    };

    b.buf = bits.buf;
    b.cnt = bits.cnt;
    b.pos = bits.pos;
    b.k = k;
    b.s = s;

    // Bits consumed so far must lie inside the band.
    if (b.pos as i64 - b.limit as i64) * 8 > b.cnt as i64 {
        return Err(DecodeError::Exhausted);
    }
    b.row += 1;
    Ok(())
}

// ---- predictive model (LL band) ------------------------------------------------------------

#[inline(always)]
fn top_line_predictive(bits: &mut Bits<'_>, cur: &mut [i32], w: usize) -> Res<(i32, i32)> {
    let mut k = 0i32;
    let mut s = 0i32;

    cur[0] = 0;
    let mut i = 0usize; // cur[i] is the last value written
    let mut length = w as i32;
    while length > 1 {
        let value = if cur[i] != 0 {
            cur[i]
        } else {
            bits.refill()?;
            if bits.flag() {
                let n = bits.read_run(&mut s, length)?;
                length -= n;
                let n = n as usize;
                cur[i + 1..i + 1 + n].fill(0);
                i += n;
                if length <= 0 {
                    break;
                }
            }
            0
        };
        let code = bits.read_code(k)?;
        cur[i + 1] = value.wrapping_add(signed(code));
        k = next_k_capped(k, code, 15);
        i += 1;
        length -= 1;
    }
    if length == 1 {
        let code = bits.read_code(k)?;
        cur[i + 1] = cur[i].wrapping_add(signed(code));
        k = next_k_capped(k, code, 15);
        i += 1;
    }
    cur[i + 1] = cur[i].wrapping_add(1);
    Ok((k, s))
}

#[inline(always)]
fn line_predictive(
    bits: &mut Bits<'_>,
    prev: &[i32],
    cur: &mut [i32],
    w: usize,
    k: i32,
    s: i32,
) -> Res<(i32, i32)> {
    let mut k = k;
    let mut s = s;

    cur[0] = prev[1];
    let mut a = 0usize; // prev[a] is the value above-left of the next sample
    let mut i = 0usize; // cur[i] is the value left of the next sample
    let mut length = w as i32;
    while length > 1 {
        let left = cur[i];
        let top = prev[a + 1];
        if left != top || left != prev[a + 2] {
            // Gradient-selected predictor.
            let top_left = prev[a];
            let delta = top.wrapping_sub(top_left);
            let neg = (delta < 0) as i32;
            let sel = ((((top_left < left) as i32) ^ neg) << 1) + (((left < top) as i32) ^ neg);
            let pred = select(sel, left.wrapping_add(delta), left, top);
            let mut code = bits.read_code(k)?;
            cur[i + 1] = pred.wrapping_add(signed(code));
            let next_delta = prev[a + 2].wrapping_sub(top).wrapping_shl(1);
            code = code.wrapping_add(abs(next_delta)) >> 1;
            a += 1;
            k = next_k_capped(k, code, 15);
            i += 1;
        } else {
            bits.refill()?;
            if bits.flag() {
                let n = bits.read_run(&mut s, length)?;
                length -= n;
                let n = n as usize;
                a += n;
                cur[i + 1..i + 1 + n].fill(left);
                i += n;
            }
            if length > 0 {
                let mut code = bits.read_code(k)?;
                cur[i + 1] = prev[a + 1].wrapping_add(signed(code));
                if length > 1 {
                    let next_delta = prev[a + 2].wrapping_sub(prev[a + 1]).wrapping_shl(1);
                    code = code.wrapping_add(abs(next_delta)) >> 1;
                    a += 1;
                }
                k = next_k_capped(k, code, 15);
                i += 1;
            }
        }
        length -= 1;
    }
    if length == 1 {
        let left = cur[i];
        let top = prev[a + 1];
        let top_left = prev[a];
        let delta = top.wrapping_sub(top_left);
        let neg = (delta < 0) as i32;
        let sel = ((((top_left < left) as i32) ^ neg) << 1) + (((left < top) as i32) ^ neg);
        let pred = select(sel, left.wrapping_add(delta), left, top);
        let code = bits.read_code(k)?;
        cur[i + 1] = pred.wrapping_add(signed(code));
        k = next_k_capped(k, code, 15);
        i += 1;
    }
    cur[i + 1] = cur[i].wrapping_add(1);
    Ok((k, s))
}

// ---- plain model (detail bands, and the LL band of planes without the "partial" flag) ------

#[inline(always)]
fn top_line_plain(
    bits: &mut Bits<'_>,
    cur: &mut [i32],
    kbuf: &mut [i32],
    w: usize,
) -> Res<(i32, i32)> {
    let mut k = 0i32;
    let mut s = 0i32;

    cur[0] = 0;
    let mut i = 0usize; // cur[i] is the last value written; kbuf[i] is the next slot
    let mut length = w as i32;
    while length > 1 {
        if cur[i] != 0 {
            let code = bits.read_code(k)?;
            cur[i + 1] = signed(code);
            k = next_k_capped(k, code, 15);
        } else {
            bits.refill()?;
            if bits.flag() {
                let n = bits.read_run(&mut s, length)?;
                length -= n;
                let n = n as usize;
                cur[i + 1..i + 1 + n].fill(0);
                kbuf[i..i + n].fill(0);
                i += n;
                if length <= 0 {
                    break;
                }
            }
            let code = bits.read_code(k)?;
            cur[i + 1] = signed(code.wrapping_add(1));
            k = next_k_capped(k, code, 15);
        }
        kbuf[i] = k;
        i += 1;
        length -= 1;
    }
    if length == 1 {
        let code = bits.read_code(k)?;
        cur[i + 1] = signed(code);
        k = next_k_capped(k, code, 15);
        kbuf[i] = k;
        i += 1;
    }
    cur[i + 1] = 0;
    Ok((k, s))
}

// Plain bands dominate full-size frame preparation.
#[inline(always)]
fn line_plain(
    bits: &mut Bits<'_>,
    prev: &[i32],
    cur: &mut [i32],
    kbuf: &mut [i32],
    w: usize,
    k: i32,
    s: i32,
) -> Res<(i32, i32)> {
    let mut k = k;
    let mut s = s;
    // The C# compares against w - 1 as a signed number; w is at least 1 here.
    let last = w - 1;

    let mut i = 0usize;
    while i < last {
        if (prev[i + 2] | prev[i + 1] | cur[i]) != 0 {
            let code = bits.read_code(k)?;
            cur[i + 1] = signed(code);
            k = next_k(k, code);
            k = adapt_k(k, kbuf[i + 1]);
        } else {
            bits.refill()?;
            if bits.flag() {
                let n = bits.read_run(&mut s, (w - i) as i32)? as usize;
                cur[i + 1..i + 1 + n].fill(0);
                kbuf[i..i + n].fill(0);
                i += n;
            }
            if i >= last {
                if i == last {
                    let code = bits.read_code(k)?;
                    cur[i + 1] = signed(code.wrapping_add(1));
                    k = next_k_capped(k, code, 15);
                    kbuf[i] = k;
                }
                i += 1;
                continue;
            }
            let code = bits.read_code(k)?;
            cur[i + 1] = signed(code.wrapping_add(1));
            k = next_k(k, code);
            k = adapt_k(k, kbuf[i + 1]);
        }
        kbuf[i] = k;
        i += 1;
    }
    if i == last {
        let code = bits.read_code(k)?;
        cur[i + 1] = signed(code);
        k = next_k_capped(k, code, 15);
        kbuf[i] = k;
    }
    Ok((k, s))
}

// ---- quantiser table -----------------------------------------------------------------------

/// Decodes the per-block quantiser parameters that precede the planes: `height` rows of `width`
/// values, predictive Golomb-Rice coded. `data` starts at the table and must reach 16 bytes or more
/// beyond `size` (the padded sample does); `lines` must hold 2 * (width + 2) values, `table`
/// width * height.
pub(crate) fn decode_qp_table(
    data: &[u8],
    size: usize,
    width: usize,
    height: usize,
    lines: &mut [i32],
    table: &mut [i32],
    cancellation: &CancellationToken,
) -> Res<()> {
    decode_qp_table_versions(data, size, width, height, lines, table, cancellation)
}

multiversion! {
    fn decode_qp_table_versions = decode_qp_table_body(data: &[u8], size: usize, width: usize, height: usize, lines: &mut [i32], table: &mut [i32], cancellation: &CancellationToken) -> Res<()>
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_qp_table_body(
    data: &[u8],
    size: usize,
    width: usize,
    height: usize,
    lines: &mut [i32],
    table: &mut [i32],
    cancellation: &CancellationToken,
) -> Res<()> {
    let limit = size;
    let mut bits = Bits {
        data,
        buf: 0,
        cnt: 0,
        pos: 0,
        hard_end: limit + 8,
    };
    let mut k = 0i32;
    let stride = width + 2;
    let lines = &mut lines[..2 * stride];
    lines.fill(0);
    let (first, second) = lines.split_at_mut(stride);

    for row in 0..height {
        if (row & 63) == 0 && cancellation.is_cancellation_requested() {
            return Err(DecodeError::Canceled);
        }
        let (prev, cur): (&[i32], &mut [i32]) = if (row & 1) != 0 {
            (&*second, &mut *first)
        } else {
            (&*first, &mut *second)
        };
        if row == 0 {
            cur[0] = 0;
            for i in 0..width {
                let qp = bits.read_qp(k)?;
                cur[i + 1] = cur[i].wrapping_add(signed(qp));
                k = next_k_capped(k, qp, 7);
            }
        } else {
            cur[0] = prev[1];
            let mut delta_h = prev[1].wrapping_sub(prev[0]);
            for i in 0..width {
                let left = cur[i];
                let top = prev[i + 1];
                let delta_v = prev[i].wrapping_sub(left);
                let neg = (delta_h < 0) as i32;
                let sel = ((((delta_v < 0) as i32) ^ neg) << 1) + (((left < top) as i32) ^ neg);
                let pred = select(sel, left.wrapping_add(delta_h), left, top);
                let qp = bits.read_qp(k)?;
                cur[i + 1] = pred.wrapping_add(signed(qp));
                if i + 1 < width {
                    delta_h = prev[i + 2].wrapping_sub(prev[i + 1]);
                    k = next_k_capped(k, qp.wrapping_add(abs(delta_h).wrapping_mul(2)) >> 1, 7);
                } else {
                    k = next_k_capped(k, qp, 7);
                }
            }
        }
        cur[width + 1] = cur[width].wrapping_add(1);
        if (bits.pos as i64 - limit as i64) * 8 > bits.cnt as i64 {
            return Err(DecodeError::Exhausted);
        }
        let dst = &mut table[row * width..(row + 1) * width];
        for (d, &v) in dst.iter_mut().zip(&cur[1..=width]) {
            *d = v.wrapping_add(4);
        }
    }
    Ok(())
}
