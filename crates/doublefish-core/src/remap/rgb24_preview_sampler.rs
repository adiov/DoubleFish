//! Port of src/DoubleFish.Core/Remap/Rgb24PreviewSampler.cs.
//!
//! Resamples an RGB24 preview using a prepared coordinate map.
//!
//! The C# has two bodies for one pixel: `Sample` (scalar) and `SampleVector` (SSE4.1, used for
//! sequential playback). They add the same products in the same order ("preserve the scalar
//! order" in the C#) and round the same way, so one body stands for both here; the
//! `sequential_playback` argument is kept for the callers but changes nothing in the result. (The
//! C# also leaves four processor threads free in that mode; here rayon's pool is used as it is.)

use super::parallel::{self, SharedFrame};
use super::{clamp_f32, Error, Result};
use crate::CancellationToken;

/// A native preview position in source edge coordinates. The first pixel centre is (0.5, 0.5).
/// Opacity ranges from zero (including invalid positions) to one. Store the float conversion of
/// the original coordinates before subtracting the half-pixel offset or quantizing a phase.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rgb24PreviewSample {
    /// Horizontal position, in source pixels from the frame's left edge.
    pub source_x: f32,
    /// Vertical position, in source pixels from the frame's top edge.
    pub source_y: f32,
    /// 0 (black) to 1 (picture).
    pub opacity: f32,
}

impl Rgb24PreviewSample {
    /// Creates a sample from its three values.
    pub const fn new(source_x: f32, source_y: f32, opacity: f32) -> Rgb24PreviewSample {
        Rgb24PreviewSample { source_x, source_y, opacity }
    }

    /// Borrow the existing float map for upload without allocating a second full-size raster.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_coordinates(samples: &[Self]) -> &[[f32; 3]] {
        const { assert!(size_of::<Rgb24PreviewSample>() == size_of::<[f32; 3]>()); }
        // SAFETY: repr(C) lays out these three f32 fields in order with the same alignment and no padding.
        unsafe { std::slice::from_raw_parts(samples.as_ptr().cast(), samples.len()) }
    }
}

const COMPONENTS: usize = 3;
const TAPS: usize = 4;

/// Fills `output` (packed RGB24, one pixel per map entry) from the packed RGB24 `source`.
#[allow(clippy::too_many_arguments)]
pub fn resample(
    source: &[u8],
    source_width: i32,
    source_height: i32,
    map: &[Rgb24PreviewSample],
    output_width: i32,
    output: &mut [u8],
    cancellation_token: &CancellationToken,
    sequential_playback: bool,
) -> Result<()> {
    Error::throw_if_less_than(i64::from(source_width), TAPS as i64, "sourceWidth")?;
    Error::throw_if_less_than(i64::from(source_height), 1, "sourceHeight")?;
    Error::throw_if_less_than(i64::from(output_width), 1, "outputWidth")?;
    let source_bytes = source_width
        .checked_mul(source_height)
        .and_then(|pixels| pixels.checked_mul(COMPONENTS as i32))
        .ok_or(Error::Overflow)?;
    if source.len() as i64 != i64::from(source_bytes) {
        return Err(Error::argument("The buffer must contain one packed RGB24 source frame.", "source"));
    }

    let output_width = output_width as usize;
    if !map.len().is_multiple_of(output_width) {
        return Err(Error::argument("The preview map must contain complete output rows.", "map"));
    }

    let map_length = i32::try_from(map.len()).map_err(|_| Error::Overflow)?;
    if output.len() as i64 != i64::from(map_length.checked_mul(COMPONENTS as i32).ok_or(Error::Overflow)?) {
        return Err(Error::argument("The buffer must hold one RGB24 pixel for every map entry.", "output"));
    }

    // Both of the C#'s bodies give the same bytes; see the file description.
    let _ = sequential_playback;
    let shared = SharedFrame::new(output);
    parallel::for_each_row(map.len() / output_width, None, cancellation_token, |row| {
        let first = row * output_width;
        let samples = &map[first..first + output_width];
        // SAFETY: the bytes of output row `row` belong to this worker alone.
        let pixels = unsafe { shared.bytes(first * COMPONENTS, output_width * COMPONENTS) };
        for (sample, pixel) in samples.iter().zip(pixels.chunks_exact_mut(COMPONENTS)) {
            sample_pixel(source, source_width, source_height, *sample, pixel);
        }

        Ok(())
    })
}

/// Fills `output` from positions that are the same in every row (`source_columns`) and in every
/// column (`source_rows`); a column that is not a number is black.
pub fn resample_separable(
    source: &[u8],
    source_width: i32,
    source_height: i32,
    source_columns: &[f32],
    source_rows: &[f32],
    output: &mut [u8],
    cancellation_token: &CancellationToken,
) -> Result<()> {
    let width = source_columns.len();
    if output.len() < source_rows.len() * width * COMPONENTS {
        return Err(Error::argument("The buffer must hold one RGB24 pixel for every position.", "output"));
    }

    let shared = SharedFrame::new(output);
    parallel::for_each_row(source_rows.len(), None, cancellation_token, |row| {
        let y = source_rows[row];
        // SAFETY: the bytes of output row `row` belong to this worker alone.
        let pixels = unsafe { shared.bytes(row * width * COMPONENTS, width * COMPONENTS) };
        for (x, pixel) in source_columns.iter().zip(pixels.chunks_exact_mut(COMPONENTS)) {
            let sample = Rgb24PreviewSample::new(*x, y, if x.is_nan() { 0.0 } else { 1.0 });
            sample_pixel(source, source_width, source_height, sample, pixel);
        }

        Ok(())
    })
}

fn sample_pixel(rgb: &[u8], width: i32, height: i32, sample: Rgb24PreviewSample, output: &mut [u8]) {
    // The C# test is `!(sample.Opacity > 0.0f)`, which also takes a value that is not a number.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(sample.opacity > 0.0) {
        output.fill(0);
        return;
    }

    let (first_x, first_y, horizontal, vertical) = get_stencil(sample.source_x, sample.source_y);

    let mut sum = 0.0_f32;
    let mut red = 0.0_f32;
    let mut green = 0.0_f32;
    let mut blue = 0.0_f32;
    let column = first_x.clamp(0, width - 1);
    for (tap_y, vertical_weight) in vertical.iter().enumerate() {
        let row = first_y.wrapping_add(tap_y as i32).clamp(0, height - 1);
        let mut source_index = (row as usize * width as usize + column as usize) * COMPONENTS;
        for (tap_x, horizontal_weight) in horizontal.iter().enumerate() {
            let weight = vertical_weight * horizontal_weight;
            sum += weight;
            red += f32::from(rgb[source_index]) * weight;
            green += f32::from(rgb[source_index + 1]) * weight;
            blue += f32::from(rgb[source_index + 2]) * weight;

            // The native horizontal cursor starts at the clamped first column. Its
            // later steps use the unclamped stencil indices, including at the left edge.
            let next_column = first_x.wrapping_add(tap_x as i32).wrapping_add(1);
            if (next_column as u32) < (width as u32) {
                source_index += COMPONENTS;
            }
        }
    }

    output[0] = to_byte(red, sum, sample.opacity);
    output[1] = to_byte(green, sum, sample.opacity);
    output[2] = to_byte(blue, sum, sample.opacity);
}

/// The first column and row of the 4 x 4 stencil of a position in edge coordinates, and its
/// horizontal and vertical weights.
pub(crate) fn get_stencil(source_x: f32, source_y: f32) -> (i32, i32, [f32; 4], [f32; 4]) {
    let x = source_x - 0.5;
    let y = source_y - 0.5;
    let horizontal = weights(x - x.floor());
    let vertical = weights(y - y.floor());
    ((x - 1.0).floor() as i32, (y - 1.0).floor() as i32, horizontal, vertical)
}

fn to_byte(channel: f32, sum: f32, opacity: f32) -> u8 {
    ((clamp_f32(channel / sum, 0.0, 255.0) * opacity) as i32) as u8
}

/// Keys a = -1, with the CPU worker's sequence of separate single-precision operations.
pub(crate) fn weights(fraction: f32) -> [f32; 4] {
    let first = 1.0 + fraction;
    let middle = 1.0 - fraction;
    let last = 2.0 - fraction;

    [
        ((5.0 - first) * first - 8.0) * first + 4.0,
        (fraction - 2.0) * fraction * fraction + 1.0,
        (middle - 2.0) * middle * middle + 1.0,
        ((5.0 - last) * last - 8.0) * last + 4.0,
    ]
}
