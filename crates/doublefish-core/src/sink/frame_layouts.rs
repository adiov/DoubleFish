//! Port of `FrameLayouts` in `src/DoubleFish.Core/Sink/VideoSink.cs`: conversions between the frame layouts,
//! row by row on several threads.
//!
//! The C# has `Vector256` loops with a scalar tail; this is the scalar meaning (shifts and masks of whole
//! numbers, so every width gives the same bits), written so that the compiler can vectorise it.

use rayon::prelude::*;

use super::video_sink::{FrameLayout, VideoSinkError};

pub(crate) struct FrameLayouts;

const MINIMUM_ROWS_PER_TASK: i32 = 64;

/// A pointer that several tasks write through, each to rows of its own.
#[derive(Clone, Copy)]
struct Shared(*mut u8);

// SAFETY: the tasks write disjoint rows (see `to_planar16`).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl FrameLayouts {
    /// Writes `source` (any layout) as three planes of 16-bit words with the 10-bit code in the high bits,
    /// rows `destination_pitch` bytes apart: the encoder's input layout.
    ///
    /// # Safety
    /// `destination` must be valid for writes of `destination_pitch * height * 3` bytes (of the last row only
    /// the first `width * 2` bytes are written).
    pub(crate) unsafe fn to_planar16(
        source: &[u8],
        layout: FrameLayout,
        width: i32,
        height: i32,
        destination: *mut u8,
        destination_pitch: i32,
        threads: i32,
    ) -> Result<(), VideoSinkError> {
        let need = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(if layout == FrameLayout::PackedXv30 { 4 } else { 6 }))
            .expect("the frame size overflows 31 bits");
        if source.len() as i64 != i64::from(need) {
            return Err(VideoSinkError::Argument(format!(
                "A {layout:?} frame of {width} x {height} has {need} bytes; {} were given. (Parameter 'source')",
                source.len()
            )));
        }

        if destination_pitch < width * 2 {
            return Err(VideoSinkError::ArgumentOutOfRange(
                "Specified argument was out of the range of valid values. (Parameter 'destinationPitch')".to_string(),
            ));
        }

        let rows = if layout == FrameLayout::PackedXv30 { height } else { height * 3 };
        let tasks = threads.min(rows / MINIMUM_ROWS_PER_TASK).clamp(1, 64);
        if tasks == 1 {
            // SAFETY: the caller's promise about `destination`; the source length was checked above.
            unsafe { rows_of(source, layout, width, height, destination, destination_pitch, 0, rows) };
            return Ok(());
        }

        let per = (rows + tasks - 1) / tasks;
        let shared = Shared(destination);
        (0..tasks).into_par_iter().for_each(|t| {
            let from = t * per;
            let to = rows.min(from + per);
            if from < to {
                let shared = shared;
                // SAFETY: as above; every task has rows of its own.
                unsafe { rows_of(source, layout, width, height, shared.0, destination_pitch, from, to) };
            }
        });
        Ok(())
    }

    /// The 10-bit codes of pixel (x, y) of a frame in any layout: for tests and checks.
    pub(crate) fn read(frame: &[u8], layout: FrameLayout, width: i32, height: i32, x: i32, y: i32) -> (i32, i32, i32) {
        let index = ((y * width) + x) as usize;
        if layout == FrameLayout::PackedXv30 {
            let w = u32::from_le_bytes(frame[index * 4..index * 4 + 4].try_into().expect("four bytes"));
            return (((w >> 10) & 0x3FF) as i32, (w & 0x3FF) as i32, ((w >> 20) & 0x3FF) as i32);
        }

        let word = |at: usize| i32::from(u16::from_le_bytes([frame[at * 2], frame[at * 2 + 1]]));
        let shift = if layout == FrameLayout::Planar16 { 6 } else { 0 };
        let plane = (width * height) as usize;
        (word(index) >> shift, word(plane + index) >> shift, word((2 * plane) + index) >> shift)
    }
}

/// Rows `from..to` of the destination (plane rows for the planar layouts, picture rows for the packed one).
///
/// # Safety
/// As [`FrameLayouts::to_planar16`], with a source of the checked length.
#[allow(clippy::too_many_arguments)]
unsafe fn rows_of(source: &[u8], layout: FrameLayout, width: i32, height: i32, destination: *mut u8, pitch: i32, from: i32, to: i32) {
    let row_bytes = width as usize * 2;
    let pitch = pitch as usize;
    match layout {
        FrameLayout::Planar16 => {
            for row in from as usize..to as usize {
                let s = &source[row * row_bytes..(row + 1) * row_bytes];
                // SAFETY: row `row` of the destination, `row_bytes` long.
                unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), destination.add(row * pitch), row_bytes) };
            }
        }
        FrameLayout::Planar10 => {
            for row in from as usize..to as usize {
                let s = &source[row * row_bytes..(row + 1) * row_bytes];
                // SAFETY: row `row` of the destination, `row_bytes` long, written by this task alone.
                let d = unsafe { std::slice::from_raw_parts_mut(destination.add(row * pitch), row_bytes) };
                for (d, s) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                    d.copy_from_slice(&(u16::from_le_bytes([s[0], s[1]]) << 6).to_le_bytes());
                }
            }
        }
        FrameLayout::PackedXv30 => {
            let plane = pitch * height as usize;
            for row in from as usize..to as usize {
                let s = &source[row * row_bytes * 2..(row + 1) * row_bytes * 2];
                // SAFETY: row `row` of each of the three planes, `row_bytes` long, written by this task alone.
                let (y, cb, cr) = unsafe {
                    let y = destination.add(row * pitch);
                    (
                        std::slice::from_raw_parts_mut(y, row_bytes),
                        std::slice::from_raw_parts_mut(y.add(plane), row_bytes),
                        std::slice::from_raw_parts_mut(y.add(2 * plane), row_bytes),
                    )
                };
                for (((s, y), cb), cr) in s.chunks_exact(4).zip(y.chunks_exact_mut(2)).zip(cb.chunks_exact_mut(2)).zip(cr.chunks_exact_mut(2)) {
                    let w = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    cb.copy_from_slice(&(((w & 0x3FF) << 6) as u16).to_le_bytes());
                    y.copy_from_slice(&((((w >> 10) & 0x3FF) << 6) as u16).to_le_bytes());
                    cr.copy_from_slice(&((((w >> 20) & 0x3FF) << 6) as u16).to_le_bytes());
                }
            }
        }
    }
}
