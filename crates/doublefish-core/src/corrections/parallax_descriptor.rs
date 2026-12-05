//! Port of src/DoubleFish.Core/Corrections/ParallaxDescriptor.cs.
//!
//! Shared preparation and sampling for fisheye feature descriptors.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::{throw_if_cancellation_requested, Error, Result};
use crate::support::cmath;
use crate::CancellationToken;

pub(crate) const BIT_COUNT: i32 = 64;
const STABILIZATION_BIT_COUNT: i32 = 128;
const PATCH_RADIUS: i32 = 12;
const BYTE_TO_UNIT: f32 = 1.0 / 255.0;
const DESCRIPTION_FILTER: [f32; 3] = [0.375, 0.25, 0.0625];
const DETECTION_FILTER_LENGTH: i32 = 5;

fn offsets() -> &'static [(i32, i32)] {
    static OFFSETS: OnceLock<Vec<(i32, i32)>> = OnceLock::new();
    OFFSETS.get_or_init(|| create_pattern(BIT_COUNT, OffsetSelection::LowBits))
}

fn stabilization_offsets() -> &'static [(i32, i32)] {
    static OFFSETS: OnceLock<Vec<(i32, i32)>> = OnceLock::new();
    OFFSETS.get_or_init(|| create_pattern(STABILIZATION_BIT_COUNT, OffsetSelection::HighBits))
}

fn detection_filter() -> &'static [f32; 5] {
    static FILTER: OnceLock<[f32; 5]> = OnceLock::new();
    FILTER.get_or_init(|| {
        normalized_kernel([
            0.20416368544101715_f32,
            0.1801738291978836_f32,
            0.12383154034614563_f32,
            0.0662822425365448_f32,
            0.027630550786852837_f32,
        ])
    })
}

/// `ParallaxDescriptor.Pattern`: the sampling offsets of the 64-bit descriptor, as (x, y).
pub(crate) fn pattern() -> &'static [(i32, i32)] {
    offsets()
}

/// `ParallaxDescriptor.ImagePreparationHalo`.
pub(crate) fn image_preparation_halo() -> i32 {
    PATCH_RADIUS + (DETECTION_FILTER_LENGTH - 1) + (DESCRIPTION_FILTER.len() as i32 - 1)
}

pub(crate) fn linear_luma(red: i32, green: i32, blue: i32) -> f32 {
    let code = (f64::from(0.299_f32 * red as f32) + 0.587 * f64::from(green) + f64::from(0.114_f32 * blue as f32)) as f32;
    let unit = code * BYTE_TO_UNIT;
    // The observed toe threshold is compared against the packed code value.
    if code < 0.04045_f32 {
        unit * (1.0_f32 / 12.92_f32)
    } else {
        cmath::pow(f64::from(unit) * (1.0 / 1.055) + 0.055 / 1.055, f64::from(2.4_f32)) as f32
    }
}

/// `PrepareImages(luma, width, height, cancellationToken)`: returns (detection, comparison).
pub(crate) fn prepare_images(
    luma: &[f32],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
) -> Result<(Vec<u8>, Vec<u8>)> {
    prepare_images_core(luma, width, height, None, false, cancellation_token)
}

/// `PrepareImageRows`: the same for `row_count` rows of the plane from `first_row` on.
pub(crate) fn prepare_image_rows(
    luma: &[f32],
    width: i32,
    first_row: i32,
    row_count: i32,
    cancellation_token: &CancellationToken,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let start = first_row.checked_mul(width).ok_or(Error::Overflow)?;
    let length = row_count.checked_mul(width).ok_or(Error::Overflow)?;
    // `luma.AsMemory(start, length)` throws for a range outside the array.
    let end = i64::from(start) + i64::from(length);
    if start < 0 || length < 0 || end > luma.len() as i64 {
        return Err(Error::argument_out_of_range_named("start"));
    }

    prepare_images_core(&luma[start as usize..end as usize], width, row_count, None, false, cancellation_token)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_stabilization_images(
    luma: &[f32],
    width: i32,
    height: i32,
    grid_x: i32,
    grid_y: i32,
    grid_width: i32,
    grid_height: i32,
    cancellation_token: &CancellationToken,
) -> Result<(Vec<u8>, Vec<u8>)> {
    const NATIVE_INSET: i32 = 7;
    let radius = DETECTION_FILTER_LENGTH - 1;
    let padding = PATCH_RADIUS + 8;
    let roi_left = 0.max(grid_x - padding);
    let roi_top = 0.max(grid_y - padding);
    let roi_width = width.min(grid_x + grid_width + padding) - roi_left;
    let roi_height = height.min(grid_y + grid_height + padding) - roi_top;
    let left = radius.max(roi_left - radius + NATIVE_INSET);
    let top = radius.max(roi_top - radius + NATIVE_INSET);
    let right = (width - radius).min(left + roi_width + 2 * (radius - NATIVE_INSET));
    let bottom = (height - radius).min(top + roi_height + 2 * (radius - NATIVE_INSET));
    prepare_images_core(luma, width, height, Some(DetectionRegion { left, top, right, bottom }), true, cancellation_token)
}

#[derive(Clone, Copy)]
struct DetectionRegion {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// `Parallel.For(first, end, options, row => ...)` over the rows of a plane of `width` columns,
/// each row writing only its own stretch of `plane`. Rows outside the plane fail as an index
/// outside the array does in the C#.
fn for_rows<T, F>(
    plane: &mut [T],
    width: usize,
    first: i32,
    end: i32,
    cancellation_token: &CancellationToken,
    body: F,
) -> Result<()>
where
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    throw_if_cancellation_requested(cancellation_token)?;
    if end <= first {
        return Ok(());
    }

    assert!(first >= 0 && width > 0 && end as usize * width <= plane.len(), "The rows lie outside the plane.");
    plane[first as usize * width..end as usize * width].par_chunks_mut(width).enumerate().try_for_each(|(offset, row)| {
        throw_if_cancellation_requested(cancellation_token)?;
        body(first as usize + offset, row);
        Ok(())
    })
}

fn prepare_images_core(
    luma: &[f32],
    width: i32,
    height: i32,
    region: Option<DetectionRegion>,
    wrap_codes: bool,
    cancellation_token: &CancellationToken,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut horizontal = vec![0_f32; luma.len()];
    let encoded = prepare_detection_image_core(luma, width, height, &mut horizontal, cancellation_token, region, wrap_codes)?;
    let detection_radius = DETECTION_FILTER_LENGTH - 1;
    let description_radius = DESCRIPTION_FILTER.len() as i32 - 1;
    let stride = width as usize;
    for_rows(&mut horizontal, stride, detection_radius, height - detection_radius, cancellation_token, |row, output| {
        let margin = (detection_radius + description_radius) as usize;
        let start = row * stride;
        for column in margin..stride.saturating_sub(margin) {
            let index = start + column;
            let mut value = (f32::from(encoded[index]) * BYTE_TO_UNIT) * DESCRIPTION_FILTER[0];
            for offset in 1..=description_radius as usize {
                let a = f32::from(encoded[index - offset]) * BYTE_TO_UNIT;
                let b = f32::from(encoded[index + offset]) * BYTE_TO_UNIT;
                value += (a + b) * DESCRIPTION_FILTER[offset];
            }

            output[column] = value;
        }
    })?;

    let border = detection_radius + description_radius;
    let mut comparison = vec![0_u8; luma.len()];
    for_rows(&mut comparison, stride, border, height - border, cancellation_token, |row, output| {
        let border = border as usize;
        let start = row * stride;
        for column in border..stride.saturating_sub(border) {
            let value = (255.0 * convolve(&horizontal, start + column, stride, &DESCRIPTION_FILTER)) as i32;
            output[column] = value.clamp(0, 255) as u8;
        }
    })?;
    Ok((encoded, comparison))
}

/// `PrepareDetectionImage(luma, width, height, cancellationToken)`.
pub(crate) fn prepare_detection_image(
    luma: &[f32],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    let mut horizontal = vec![0_f32; luma.len()];
    prepare_detection_image_core(luma, width, height, &mut horizontal, cancellation_token, None, false)
}

fn prepare_detection_image_core(
    luma: &[f32],
    width: i32,
    height: i32,
    horizontal: &mut [f32],
    cancellation_token: &CancellationToken,
    region: Option<DetectionRegion>,
    wrap_codes: bool,
) -> Result<Vec<u8>> {
    let filter = detection_filter();
    let mut encoded = vec![0_u8; luma.len()];
    let radius = DETECTION_FILTER_LENGTH - 1;
    let left = region.map_or(radius, |region| region.left);
    let right = region.map_or(width - radius, |region| region.right);
    let top = region.map_or(0, |region| region.top);
    let bottom = region.map_or(height, |region| region.bottom);
    let stride = width as usize;
    for_rows(horizontal, stride, top, bottom, cancellation_token, |row, output| {
        let start = row * stride;
        for column in left..right {
            output[column as usize] = convolve(luma, start + column as usize, 1, filter);
        }
    })?;

    let horizontal: &[f32] = horizontal;
    for_rows(
        &mut encoded,
        stride,
        region.map_or(radius, |region| region.top),
        region.map_or(height - radius, |region| region.bottom),
        cancellation_token,
        |row, output| {
            let padded = (row as i32) - radius < top || (row as i32) + radius >= bottom;
            let start = row * stride;
            for column in left..right {
                let index = start + column as usize;
                let linear = if padded {
                    convolve_at_row_boundary(horizontal, index, width, row as i32, top, bottom, filter)
                } else {
                    convolve(horizontal, index, stride, filter)
                };
                let srgb = if linear < 0.0031308_f32 {
                    linear * 12.92_f32
                } else {
                    1.055_f32 * cmath::pow_f32(linear, 1.0_f32 / 2.4_f32) - 0.055_f32
                };
                let code = ((1023.0_f32 * srgb) as i32) >> 2;
                // The stabilization detector takes the low byte after shifting the encoded luma.
                output[column as usize] = if wrap_codes { code as u8 } else { code.clamp(0, 255) as u8 };
            }
        },
    )?;

    Ok(encoded)
}

fn convolve_at_row_boundary(
    samples: &[f32],
    index: usize,
    stride: i32,
    row: i32,
    top: i32,
    bottom: i32,
    weights: &[f32],
) -> f32 {
    let at = |delta: i32| samples[(index as i64 + i64::from(delta)) as usize];
    let mut filtered = samples[index] * weights[0];
    for offset in 1..weights.len() as i32 {
        let above = (top.max(row - offset) - row) * stride;
        let below = ((bottom - 1).min(row + offset) - row) * stride;
        filtered += (at(above) + at(below)) * weights[offset as usize];
    }

    filtered
}

/// `ParallaxDescriptor.Describe`: the 64-bit descriptor of the point (x, y).
pub(crate) fn describe(image: &[u8], width: i32, x: i32, y: i32) -> u64 {
    describe_part(image, width, y * width + x, offsets())
}

/// `ParallaxDescriptor.DescribeStabilization`: the 128-bit descriptor of the point (x, y).
pub(crate) fn describe_stabilization(image: &[u8], width: i32, x: i32, y: i32) -> u128 {
    let center = y * width + x;
    let offsets = stabilization_offsets();
    let first = describe_part(image, width, center, &offsets[..(BIT_COUNT + 1) as usize]);
    let second = describe_part(image, width, center, &offsets[BIT_COUNT as usize..]);
    (u128::from(second) << BIT_COUNT) | u128::from(first)
}

fn describe_part(image: &[u8], width: i32, center: i32, offsets: &[(i32, i32)]) -> u64 {
    let at = |offset: (i32, i32)| image[(center + offset.1 * width + offset.0) as usize];
    let mut previous = at(offsets[0]);
    let mut descriptor = 0_u64;
    for bit in 0..offsets.len() - 1 {
        let current = at(offsets[bit + 1]);
        if previous <= current {
            descriptor |= 1_u64 << bit;
        }

        previous = current;
    }

    descriptor
}

fn normalized_kernel(mut weights: [f32; 5]) -> [f32; 5] {
    let mut sum = weights[0];
    for weight in &weights[1..] {
        sum += weight * 2.0;
    }

    let scale = 1.0 / sum;
    for weight in &mut weights {
        *weight *= scale;
    }

    weights
}

#[inline]
fn convolve(samples: &[f32], index: usize, stride: usize, weights: &[f32]) -> f32 {
    let mut filtered = samples[index] * weights[0];
    for offset in 1..weights.len() {
        let delta = offset * stride;
        filtered += (samples[index - delta] + samples[index + delta]) * weights[offset];
    }

    filtered
}

fn create_pattern(bits: i32, offset_selection: OffsetSelection) -> Vec<(i32, i32)> {
    let mut cloud = [(0_i32, 0_i32); 512];
    let mut normal = PolarNormal::new(2520318559576078924);
    for point in &mut cloud {
        normal.next();
        let x = normal.next() as i32 % (PATCH_RADIUS + 1);
        let y = normal.next() as i32 % (PATCH_RADIUS + 1);
        *point = (x, y);
    }

    let mut selection = MersenneTwister64::new(8247538000375353181);
    let mut pattern = vec![(0_i32, 0_i32); bits as usize + 1];
    for index in 0..pattern.len() {
        loop {
            let word = selection.next();
            let candidate = cloud[match offset_selection {
                OffsetSelection::HighBits => (word >> 55) as usize,
                OffsetSelection::LowBits => (word & 511) as usize,
            }];
            let previous = &pattern[..index];
            let central = candidate.0.abs() <= PATCH_RADIUS / 2 && candidate.1.abs() <= PATCH_RADIUS / 2;
            if central != ((index as i32) < bits / 2)
                || previous.contains(&candidate)
                || (index > 0 && neighbours(candidate, previous[index - 1]))
                || (index > 2 && neighbours(candidate, previous[index - 2]))
            {
                continue;
            }

            pattern[index] = candidate;
            break;
        }
    }

    pattern
}

fn neighbours(first: (i32, i32), second: (i32, i32)) -> bool {
    (first.0 - second.0).abs() <= 1 && (first.1 - second.1).abs() <= 1
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OffsetSelection {
    LowBits,
    HighBits,
}

struct PolarNormal {
    uniform: MersenneTwister64,
    spare: Option<f64>,
}

impl PolarNormal {
    fn new(seed: u64) -> PolarNormal {
        PolarNormal { uniform: MersenneTwister64::new(seed), spare: None }
    }

    fn next(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare * 68.0;
        }

        let (mut x, mut y, mut squared_radius);
        loop {
            x = self.uniform_signed();
            y = self.uniform_signed();
            squared_radius = y * y + x * x;
            if !(squared_radius >= 1.0 || x == 0.0 || y == 0.0) {
                break;
            }
        }

        let scale = (-2.0 * cmath::ln(squared_radius) / squared_radius).sqrt();
        self.spare = Some(y * scale);
        x * scale * 68.0
    }

    fn uniform_signed(&mut self) -> f64 {
        (self.uniform.next() as f64 / 18446744073709551616.0) * 2.0 - 1.0
    }
}

struct MersenneTwister64 {
    words: [u64; 312],
    index: usize,
}

impl MersenneTwister64 {
    fn new(seed: u64) -> MersenneTwister64 {
        let mut words = [0_u64; 312];
        words[0] = seed;
        for index in 1..words.len() {
            let previous = words[index - 1];
            words[index] = (previous ^ (previous >> 62)).wrapping_mul(6364136223846793005).wrapping_add(index as u64);
        }

        MersenneTwister64 { words, index: 312 }
    }

    fn next(&mut self) -> u64 {
        if self.index == self.words.len() {
            for index in 0..self.words.len() {
                let combined = (self.words[index] & 0xffff_ffff_8000_0000)
                    | (self.words[(index + 1) % self.words.len()] & 0x7fff_ffff);
                let twisted = (combined >> 1) ^ if (combined & 1) == 0 { 0 } else { 0xb502_6f5a_a966_19e9 };
                self.words[index] = self.words[(index + 156) % self.words.len()] ^ twisted;
            }

            self.index = 0;
        }

        let mut word = self.words[self.index];
        self.index += 1;
        word ^= (word >> 29) & 0x5555_5555_5555_5555;
        word ^= (word << 17) & 0x71d6_7fff_eda6_0000;
        word ^= (word << 37) & 0xfff7_eee0_0000_0000;
        word ^ (word >> 43)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The generator is the standard MT19937-64: its 1st and 10000th outputs for the reference
    // seed 5489 are published with the algorithm.
    #[test]
    fn the_generator_is_the_standard_64_bit_mersenne_twister() {
        let mut generator = MersenneTwister64::new(5489);
        assert_eq!(14514284786278117030, generator.next());
        for _ in 1..9999 {
            generator.next();
        }

        assert_eq!(9981545732273789042, generator.next());
    }

    #[test]
    fn patterns_have_one_offset_more_than_bits_inside_the_patch() {
        assert_eq!(65, pattern().len());
        assert_eq!(129, stabilization_offsets().len());
        for &(x, y) in pattern().iter().chain(stabilization_offsets()) {
            assert!(x.abs() <= PATCH_RADIUS && y.abs() <= PATCH_RADIUS);
        }

        assert_eq!(18, image_preparation_halo());
    }
}
