//! Port of src/DoubleFish.Core/Color/R5CAvcVerticalFilter.cs.
//!
//! Reconstructs the measured R5 C AVC picture and stabilization reader outputs.
//!
//! The C# has `Avx2.IsSupported` loops next to its scalar code in `PromoteLuma` and
//! `ReconstructChroma`. Both give the same words for every input, so the scalar code is ported
//! once:
//! - `PromoteSamples` clips the bytes (`Sse2.Max/Min`, limited range only), widens them to 16-bit
//!   lanes and shifts left by two. For full range it adds `(128 + 3 * sample) >> 8` in the 16-bit
//!   lane (at most 893, no overflow), and `(1027 * sample + 128) >> 8` of the scalar code is
//!   `4 * sample + ((3 * sample + 128) >> 8)` exactly, because `1024 * sample` is a multiple of 256.
//! - `WeightedChroma` multiplies the interleaved pairs with `MultiplyAddAdjacent` (pmaddwd):
//!   `111 * a + 29 * b` and `-3 * c - 9 * d` as exact 32-bit sums, adds 64 and shifts right
//!   arithmetically by 7, as the scalar code does. The results lie in -96..=1119, so
//!   `PackSignedSaturate` never saturates, and the 16-bit `Max`/`Min` are the scalar clamp.
//!   (`UnpackLow`/`UnpackHigh` and the pack work per 128-bit half, which together keeps the columns
//!   in order.)

use rayon::prelude::*;

use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::MediaInfo;
use crate::CancellationToken;

pub(crate) fn matches_source(source: &MediaInfo) -> bool {
    matches!(source.width, 3840 | 4096)
        && source.height == 2160
        && source.video_codec == "h264"
        && source.pixel_format == "yuv420p"
        && source.bit_depth == 8
        && source.color_range.as_deref() == Some("tv")
        && source.color_matrix.as_deref() == Some("bt709")
        && source.color_transfer.as_deref() == Some("bt709")
        && source.color_primaries.as_deref() == Some("bt709")
        && !source.has_recorded_canon_log3
}

/// Filters the three planes of a limited-range 4:2:0 frame vertically with the weights 1, 2, 1.
///
/// The C# takes a `ParallelOptions`, of which only the cancellation token matters here.
///
/// # Errors
/// [`Error::Cancelled`]; [`Error::ArgumentOutOfRange`] for a negative size or a buffer that is
/// too short for the frame (the C# fails inside the row loop on the slice).
pub(crate) fn filter_limited_420(
    source: &[u8],
    destination: &mut [u8],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if height <= 0 {
        return Ok(());
    }

    let width = usize::try_from(width).map_err(|_| Error::argument_out_of_range("width"))?;
    let height = height as usize;
    let luma_samples = width.checked_mul(height).ok_or(Error::Overflow)?;
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let chroma_samples = chroma_width * chroma_height;
    let frame_samples = luma_samples + 2 * chroma_samples;
    if source.len() < frame_samples {
        return Err(Error::argument_out_of_range("source"));
    }
    if destination.len() < frame_samples {
        return Err(Error::argument_out_of_range("destination"));
    }

    let (luma, chroma) = destination.split_at_mut(luma_samples);
    let (cb, cr) = chroma.split_at_mut(chroma_samples);
    filter_plane(&source[..luma_samples], luma, width, height, 235, cancellation_token)?;
    filter_plane(
        &source[luma_samples..luma_samples + chroma_samples],
        cb,
        chroma_width,
        chroma_height,
        240,
        cancellation_token,
    )?;
    filter_plane(
        &source[luma_samples + chroma_samples..],
        &mut cr[..chroma_samples],
        chroma_width,
        chroma_height,
        240,
        cancellation_token,
    )
}

fn filter_plane(
    input: &[u8],
    output: &mut [u8],
    width: usize,
    height: usize,
    white: i32,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }

    output.par_chunks_mut(width).enumerate().try_for_each(|(row, destination)| {
        throw_if_cancellation_requested(cancellation_token)?;
        filter_row(input, destination, row, width, height, white);
        Ok(())
    })
}

pub(crate) fn luma_code_10bit(above: u8, center: u8, below: u8) -> i32 {
    // The stabilization reader clips each tap, then keeps the two fractional bits.
    weighted_sum(i32::from(above).clamp(16, 235), i32::from(center).clamp(16, 235), i32::from(below).clamp(16, 235))
}

pub(crate) fn luma_code_10bit_full_range(above: u8, center: u8, below: u8) -> i32 {
    // The full-range reader promotes each tap before it rounds the vertical mean.
    (weighted_sum(promote_full_range(above), promote_full_range(center), promote_full_range(below)) + 2) >> 2
}

/// Promotes an 8-bit 4:2:0 frame to 10-bit 4:2:2: `destination` receives little-endian 16-bit
/// words, the luma plane (`width * height` words) and then the two chroma planes
/// (`width * height / 2` words each, `width / 2` per row).
///
/// The C# takes a `ParallelOptions`, of which only the cancellation token matters here.
///
/// # Errors
/// [`Error::Cancelled`]; [`Error::Argument`] for a frame of one row (where the C# `Math.Clamp`
/// gets a maximum below its minimum); [`Error::ArgumentOutOfRange`] for a negative size or a
/// buffer that is too short for the frame.
pub(crate) fn promote_picture_420_to_422(
    source: &[u8],
    destination: &mut [u8],
    width: i32,
    height: i32,
    full_range: bool,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if height <= 0 {
        return Ok(());
    }

    let last_chroma_row = height / 2 - 1;
    if last_chroma_row < 0 {
        return Err(Error::Argument(format!("'0' cannot be greater than {last_chroma_row}.")));
    }

    let width = usize::try_from(width).map_err(|_| Error::argument_out_of_range("width"))?;
    let height = height as usize;
    let last_chroma_row = last_chroma_row as usize;
    let luma_samples = width.checked_mul(height).ok_or(Error::Overflow)?;
    let chroma_width = width / 2;
    let source_chroma_samples = luma_samples / 4;
    let destination_chroma_samples = luma_samples / 2;
    let destination_words = if chroma_width == 0 {
        luma_samples
    } else {
        luma_samples + destination_chroma_samples + height * chroma_width
    };
    // The last row of a frame with an odd number of rows reads the chroma row after the last one.
    if source.len() < luma_samples + 2 * source_chroma_samples
        || height.div_ceil(2) * chroma_width > source_chroma_samples
    {
        return Err(Error::argument_out_of_range("source"));
    }
    if destination.len() / WORD_BYTES < destination_words {
        return Err(Error::argument_out_of_range("destination"));
    }
    if width == 0 {
        return Ok(());
    }

    let (luma, chroma) = destination.split_at_mut(luma_samples * WORD_BYTES);
    let luma_rows = luma.par_chunks_mut(width * WORD_BYTES).enumerate();
    if chroma_width == 0 {
        return luma_rows.try_for_each(|(row, luma_row)| {
            throw_if_cancellation_requested(cancellation_token)?;
            promote_luma(&source[row * width..(row + 1) * width], luma_row, full_range);
            Ok(())
        });
    }

    // Row `row` of each chroma plane starts `row * chroma_width` words into the plane, and the
    // planes are `destination_chroma_samples` words apart.
    let (cb, cr) = chroma.split_at_mut(destination_chroma_samples * WORD_BYTES);
    let chroma_row_bytes = chroma_width * WORD_BYTES;
    luma_rows.zip(cb.par_chunks_mut(chroma_row_bytes)).zip(cr.par_chunks_mut(chroma_row_bytes)).try_for_each(
        |(((row, luma_row), cb_row), cr_row)| {
            throw_if_cancellation_requested(cancellation_token)?;
            promote_luma(&source[row * width..(row + 1) * width], luma_row, full_range);

            // Evaluate Catmull-Rom at the quarter-row chroma phase. Mirror the taps on odd rows.
            let chroma_row = row / 2;
            let toward_previous = row & 1 == 0;
            let step = |rows: usize| -> usize {
                let moved = if toward_previous { chroma_row.saturating_sub(rows) } else { chroma_row + rows };
                moved.min(last_chroma_row) * chroma_width
            };
            let step_back = |rows: usize| -> usize {
                let moved = if toward_previous { chroma_row + rows } else { chroma_row.saturating_sub(rows) };
                moved.min(last_chroma_row) * chroma_width
            };
            let origin = chroma_row * chroma_width;
            let near = step(1);
            let far = step(2);
            let opposite = step_back(1);
            for (plane, promoted) in [cb_row, cr_row].into_iter().enumerate() {
                let start = luma_samples + plane * source_chroma_samples;
                let chroma = &source[start..start + source_chroma_samples];
                reconstruct_chroma(chroma, &mut promoted[..chroma_row_bytes], origin, near, far, opposite, full_range);
            }
            Ok(())
        },
    )
}

/// Bytes of one little-endian 16-bit word.
const WORD_BYTES: usize = 2;

#[inline]
fn write_word(words: &mut [u8], index: usize, value: u16) {
    words[index * WORD_BYTES..index * WORD_BYTES + WORD_BYTES].copy_from_slice(&value.to_le_bytes());
}

fn promote_luma(source: &[u8], destination: &mut [u8], full_range: bool) {
    for (x, sample) in source.iter().enumerate() {
        write_word(destination, x, promote_sample(*sample, full_range, 235) as u16);
    }
}

fn reconstruct_chroma(
    source: &[u8],
    destination: &mut [u8],
    origin: usize,
    near: usize,
    far: usize,
    opposite: usize,
    full_range: bool,
) {
    let minimum = if full_range { 0 } else { 64 };
    let maximum = if full_range { 1023 } else { 960 };
    for x in 0..destination.len() / WORD_BYTES {
        let value = 111 * promote_sample(source[origin + x], full_range, 240)
            + 29 * promote_sample(source[near + x], full_range, 240)
            - 3 * promote_sample(source[far + x], full_range, 240)
            - 9 * promote_sample(source[opposite + x], full_range, 240);
        write_word(destination, x, ((value + 64) >> 7).clamp(minimum, maximum) as u16);
    }
}

#[inline]
fn promote_sample(sample: u8, full_range: bool, white: i32) -> i32 {
    if full_range {
        promote_full_range(sample)
    } else {
        i32::from(sample).clamp(16, white) << 2
    }
}

#[inline]
fn promote_full_range(sample: u8) -> i32 {
    (1027 * i32::from(sample) + 128) >> 8
}

fn filter_row(input: &[u8], destination: &mut [u8], row: usize, width: usize, height: usize, white: i32) {
    let above_row = row.saturating_sub(1);
    let below_row = (height - 1).min(row + 1);
    let above = &input[above_row * width..above_row * width + width];
    let center = &input[row * width..row * width + width];
    let below = &input[below_row * width..below_row * width + width];
    for x in 0..width {
        // The eight-bit output rounds the filtered value before clipping to nominal code levels.
        destination[x] = ((weighted_sum(i32::from(above[x]), i32::from(center[x]), i32::from(below[x])) + 2) >> 2)
            .clamp(16, white) as u8;
    }
}

#[inline]
fn weighted_sum(above: i32, center: i32, below: i32) -> i32 {
    above + 2 * center + below
}

/// What the `oracle_tests` of the MP4 colour files share: the generator of the test frames and
/// the reader for the reference files generated on an AVX2 processor.
#[cfg(test)]
pub(crate) mod oracle_support {
    use std::path::{Path, PathBuf};

    /// x = 1664525 x + 1013904223 (mod 2^32), one byte from the top bits: as in the oracle's `Lcg`.
    pub(crate) struct Lcg(u32);

    impl Lcg {
        pub(crate) fn new(seed: u32) -> Lcg {
            Lcg(seed)
        }

        pub(crate) fn byte(&mut self) -> u8 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 24) as u8
        }

        pub(crate) fn bytes(&mut self, count: usize) -> Vec<u8> {
            (0..count).map(|_| self.byte()).collect()
        }
    }

    /// The folder with the reference files, or `None` (after printing a note) when the oracle
    /// has not been run on this machine.
    pub(crate) fn folder(_test_name: &str) -> Option<PathBuf> {
        crate::support::test_support::reference_folder("color-mp4/out")
    }

    pub(crate) fn read(folder: &Path, name: &str) -> Vec<u8> {
        let path = folder.join(format!("{name}.bin"));
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    pub(crate) fn read_f32(folder: &Path, name: &str) -> Vec<f32> {
        read(folder, name).chunks_exact(4).map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).collect()
    }

    pub(crate) fn read_i32(folder: &Path, name: &str) -> Vec<i32> {
        read(folder, name).chunks_exact(4).map(|bytes| i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).collect()
    }

    /// Compares two buffers byte for byte (so also word for word) and names the first difference.
    #[track_caller]
    pub(crate) fn assert_same(name: &str, expected: &[u8], actual: &[u8]) {
        assert_eq!(expected.len(), actual.len(), "{name}: length");
        if let Some(index) = (0..expected.len()).find(|index| expected[*index] != actual[*index]) {
            panic!("{name}: byte {index} is {} in the port and {} in the C#", actual[index], expected[index]);
        }
    }

    /// Compares two float tables bit for bit.
    #[track_caller]
    pub(crate) fn assert_same_f32(name: &str, expected: &[f32], actual: &[f32]) {
        assert_eq!(expected.len(), actual.len(), "{name}: length");
        for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
            assert!(
                expected.to_bits() == actual.to_bits(),
                "{name}: entry {index} is {actual} in the port and {expected} in the C#"
            );
        }
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::oracle_support::{assert_same, folder, read, read_i32, Lcg};
    use super::*;

    #[test]
    fn filter_limited_420_matches_the_csharp_output() {
        let Some(folder) = folder("filter_limited_420_matches_the_csharp_output") else {
            return;
        };
        for (width, height) in [(64, 8), (70, 6), (37, 5), (2, 4), (16, 2), (33, 7)] {
            let luma = width * height;
            let chroma = (width / 2) * (height / 2);
            let input = Lcg::new((1000 + width * 31 + height) as u32).bytes(luma + 2 * chroma);
            let mut output = vec![0_u8; input.len()];
            filter_limited_420(&input, &mut output, width as i32, height as i32, &CancellationToken::none()).unwrap();
            let name = format!("filter_limited_{width}x{height}");
            assert_same(&name, &read(&folder, &name), &output);
        }
    }

    #[test]
    fn promote_picture_420_to_422_matches_the_csharp_output_on_avx2() {
        let Some(folder) = folder("promote_picture_420_to_422_matches_the_csharp_output_on_avx2") else {
            return;
        };
        for (width, height) in [(64, 8), (70, 6), (38, 8), (34, 4), (16, 2), (32, 2), (2, 8), (37, 6)] {
            for full_range in [false, true] {
                let luma = width * height;
                let seed = 2000 + width * 31 + height + if full_range { 7 } else { 0 };
                let input = Lcg::new(seed as u32).bytes(luma + 2 * (luma / 4));
                let mut output = vec![0_u8; luma * 4];
                promote_picture_420_to_422(
                    &input,
                    &mut output,
                    width as i32,
                    height as i32,
                    full_range,
                    &CancellationToken::none(),
                )
                .unwrap();
                let name = format!("promote_{width}x{height}_{}", if full_range { "full" } else { "limited" });
                assert_same(&name, &read(&folder, &name), &output);
            }
        }
    }

    #[test]
    fn luma_codes_match_the_csharp_output() {
        let Some(folder) = folder("luma_codes_match_the_csharp_output") else {
            return;
        };
        let limited = read_i32(&folder, "luma_code_10bit");
        let full = read_i32(&folder, "luma_code_10bit_full_range");
        assert_eq!(65536, limited.len());
        assert_eq!(65536, full.len());
        let mut lcg = Lcg::new(3000);
        for index in 0..limited.len() {
            let (above, center, below) = (lcg.byte(), lcg.byte(), lcg.byte());
            assert_eq!(limited[index], luma_code_10bit(above, center, below), "{above} {center} {below}");
            assert_eq!(full[index], luma_code_10bit_full_range(above, center, below), "{above} {center} {below}");
        }
    }
}
