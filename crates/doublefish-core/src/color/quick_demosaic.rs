//! Port of src/DoubleFish.Core/Color/QuickDemosaic.cs.
//!
//! Quick RAW interpolation at full and reduced decode sizes. Input and output use camera codes
//! before white balance, exposure, camera matrix and output transfer worker. Optical corrections
//! are separate stages.
//!
//! The C# also rejects a Bayer buffer that overlaps the RGB buffer; a `&[u16]` and a `&mut [u16]`
//! cannot overlap in Rust, so that check has no counterpart here.

use rayon::prelude::*;

use super::{throw_if_cancellation_requested, Error, Result};
use crate::CancellationToken;

pub(crate) const WORKING_BORDER_X: i32 = 16;
pub(crate) const WORKING_BORDER_Y: i32 = 8;
/// The C# default of `maximum_code` in [`develop`] and [`develop_with_working_margins`].
pub(crate) const DEFAULT_MAXIMUM_CODE: i32 = 4095;
const VERTICAL_MARGIN: usize = 2;
const HORIZONTAL_COLOR_MARGIN: usize = 4;
const VERTICAL_GREEN_MARGIN: usize = 2;
const HORIZONTAL_GREEN_MARGIN: usize = 6;
const DETAIL_STRENGTH: i32 = 24;

/// Develops a contiguous Bayer raster to packed RGB. Red site 0, 1, 2 or 3 is the location of the
/// red sample in the first 2x2 cell, in row order. Output retains the source code range.
///
/// C# defaults: `cancellation_token` none, `maximum_code` [`DEFAULT_MAXIMUM_CODE`].
pub(crate) fn develop(
    bayer: &[u16],
    width: i32,
    height: i32,
    red_site: i32,
    rgb: &mut [u16],
    cancellation_token: &CancellationToken,
    maximum_code: i32,
) -> Result<()> {
    if width < 16 || (width & 1) != 0 {
        return Err(Error::argument_out_of_range("width"));
    }
    if height < 16 || (height & 1) != 0 {
        return Err(Error::argument_out_of_range("height"));
    }
    if red_site as u32 > 3 {
        return Err(Error::argument_out_of_range("redSite"));
    }
    if !(1..=i32::from(u16::MAX)).contains(&maximum_code) {
        return Err(Error::argument_out_of_range("maximumCode"));
    }

    let pixels = width.checked_mul(height).ok_or(Error::Overflow)?;
    if bayer.len() != pixels as usize {
        return Err(Error::Argument(
            "The Bayer buffer does not fit the raster dimensions. (Parameter 'bayer')".to_string(),
        ));
    }
    if rgb.len() as i64 != i64::from(pixels.checked_mul(3).ok_or(Error::Overflow)?) {
        return Err(Error::Argument(
            "The RGB buffer must be separate from the Bayer buffer and hold three samples per pixel. (Parameter 'rgb')"
                .to_string(),
        ));
    }

    let width = width as usize;
    let height = height as usize;
    throw_if_cancellation_requested(cancellation_token)?;
    // Each row depends on the Bayer raster only, so the result does not depend on the threads.
    rgb.par_chunks_mut(width * 3).enumerate().try_for_each_init(
        || vec![0_i32; width * 4],
        |scratch, (y, row_rgb)| {
            throw_if_cancellation_requested(cancellation_token)?;
            interpolate_row(bayer, row_rgb, scratch, width, height, red_site, y, maximum_code);
            Ok(())
        },
    )
}

/// Develops the picture window (`picture` is X, Y, width, height) and fixed working margins,
/// reflecting missing Bayer samples at the coded edges.
///
/// C# defaults: `cancellation_token` none, `maximum_code` [`DEFAULT_MAXIMUM_CODE`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn develop_with_working_margins(
    bayer: &[u16],
    source_width: i32,
    source_height: i32,
    picture: (i32, i32, i32, i32),
    red_site: i32,
    rgb: &mut [u16],
    cancellation_token: &CancellationToken,
    maximum_code: i32,
) -> Result<()> {
    let (picture_x, picture_y, picture_width, picture_height) = picture;
    if source_width < 2
        || source_height < 2
        || i64::from(source_width) * i64::from(source_height) != bayer.len() as i64
        || picture_x < 0
        || picture_y < 0
        || picture_width <= 0
        || picture_height <= 0
        || i64::from(picture_x) + i64::from(picture_width) > i64::from(source_width)
        || i64::from(picture_y) + i64::from(picture_height) > i64::from(source_height)
    {
        return Err(Error::Argument("The picture window and RGB buffer must fit the source Bayer raster.".to_string()));
    }

    let width = picture_width.checked_add(2 * WORKING_BORDER_X).ok_or(Error::Overflow)?;
    let height = picture_height.checked_add(2 * WORKING_BORDER_Y).ok_or(Error::Overflow)?;
    let offset_x = picture_x - WORKING_BORDER_X;
    let offset_y = picture_y - WORKING_BORDER_Y;
    if offset_x == 0 && offset_y == 0 && source_width == width && source_height == height {
        return develop(bayer, width, height, red_site, rgb, cancellation_token, maximum_code);
    }

    let left = 0.max(-offset_x);
    let right = width.min(source_width - offset_x);
    let corrected_red_site = red_site ^ (offset_x & 1) ^ ((offset_y & 1) << 1);
    let mut work = vec![0_u16; width.checked_mul(height).ok_or(Error::Overflow)? as usize];
    throw_if_cancellation_requested(cancellation_token)?;
    let source_stride = source_width as usize;
    work.par_chunks_mut(width as usize).enumerate().try_for_each(|(y, target)| -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let source_y = reflect_edge(y as i32 + offset_y, source_height) as usize;
        let source = &bayer[source_y * source_stride..(source_y + 1) * source_stride];
        for x in 0..left {
            target[x as usize] = source[reflect_edge(x + offset_x, source_width) as usize];
        }
        target[left as usize..right as usize]
            .copy_from_slice(&source[(left + offset_x) as usize..(right + offset_x) as usize]);
        for x in right..width {
            target[x as usize] = source[reflect_edge(x + offset_x, source_width) as usize];
        }
        Ok(())
    })?;
    develop(&work, width, height, corrected_red_site, rgb, cancellation_token, maximum_code)
}

fn reflect_edge(index: i32, size: i32) -> i32 {
    if (index as u32) < size as u32 {
        return index;
    }

    let period = (size - 1) * 2;
    let phase = index.abs() % period;
    phase.min(period - phase)
}

#[allow(clippy::too_many_arguments)]
fn interpolate_row(
    bayer: &[u16],
    rgb: &mut [u16],
    scratch: &mut [i32],
    width: usize,
    height: usize,
    red_site: i32,
    y: usize,
    maximum_code: i32,
) {
    scratch[..width * 4].fill(0);
    let (vertical_red, rest) = scratch.split_at_mut(width);
    let (vertical_green, rest) = rest.split_at_mut(width);
    let (vertical_blue, rest) = rest.split_at_mut(width);
    let refined_green = &mut rest[..width];

    let row_phase = (((y & 1) << 1) as i32) ^ red_site;
    let row = &bayer[y * width..(y + 1) * width];
    if y >= VERTICAL_MARGIN && y < height - VERTICAL_MARGIN {
        prepare_vertical(bayer, width, y, row_phase, row, vertical_red, vertical_green, vertical_blue, maximum_code);
        refined_green.copy_from_slice(vertical_green);
        refine_vertical_green(bayer, width, y, row_phase, row, refined_green, maximum_code);
    }

    for x in 0..width {
        let site = row_phase ^ (x & 1) as i32;
        let mut r = if site == 0 { i32::from(row[x]) } else { 0 };
        let mut g = 0;
        let mut b = if site == 3 { i32::from(row[x]) } else { 0 };
        if x >= HORIZONTAL_COLOR_MARGIN && x < width - HORIZONTAL_COLOR_MARGIN - 1 {
            r = filter_horizontal_color(vertical_red, x, maximum_code);
            let green_outer = vertical_green[x - 2] + 6 * vertical_green[x] + vertical_green[x + 2];
            let green_inner = vertical_green[x - 1] + vertical_green[x + 1];
            g = maximum_code.min(((green_outer >> 3) + (green_inner >> 1)) >> 1);
            b = filter_horizontal_color(vertical_blue, x, maximum_code);
        }

        let mut detail = if site == 1 || site == 2 { i32::from(row[x]) } else { 0 };
        if x >= HORIZONTAL_GREEN_MARGIN && x < width - HORIZONTAL_GREEN_MARGIN - 1 {
            detail = refine_horizontal_green(refined_green, x, maximum_code);
        }

        let correction = ((detail - g) * DETAIL_STRENGTH) >> 5;
        let pixel = x * 3;
        rgb[pixel] = (r + correction).clamp(0, maximum_code) as u16;
        rgb[pixel + 1] = (g + correction).clamp(0, maximum_code) as u16;
        rgb[pixel + 2] = (b + correction).clamp(0, maximum_code) as u16;
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_vertical(
    bayer: &[u16],
    width: usize,
    y: usize,
    row_phase: i32,
    row: &[u16],
    red: &mut [i32],
    green: &mut [i32],
    blue: &mut [i32],
    maximum_code: i32,
) {
    let far_above = &bayer[(y - 2) * width..(y - 1) * width];
    let above = &bayer[(y - 1) * width..y * width];
    let below = &bayer[(y + 1) * width..(y + 2) * width];
    let far_below = &bayer[(y + 2) * width..(y + 3) * width];
    for x in 0..width - 1 {
        // For one CFA column, the center and distant samples contain the same color.
        // The two adjacent rows contain one other color.
        let outer = maximum_code.min((i32::from(far_above[x]) + 6 * i32::from(row[x]) + i32::from(far_below[x])) >> 3);
        let inner = maximum_code.min((i32::from(above[x]) + i32::from(below[x])) >> 1);
        match row_phase ^ (x & 1) as i32 {
            0 => {
                red[x] = outer;
                green[x] = inner;
            }
            1 => {
                green[x] = outer;
                blue[x] = inner;
            }
            2 => {
                green[x] = outer;
                red[x] = inner;
            }
            3 => {
                blue[x] = outer;
                green[x] = inner;
            }
            _ => {}
        }
    }
}

fn refine_vertical_green(
    bayer: &[u16],
    width: usize,
    y: usize,
    row_phase: i32,
    row: &[u16],
    green: &mut [i32],
    maximum_code: i32,
) {
    let far_above = &bayer[(y - 2) * width..(y - 1) * width];
    let above = &bayer[(y - 1) * width..y * width];
    let below = &bayer[(y + 1) * width..(y + 2) * width];
    let far_below = &bayer[(y + 2) * width..(y + 3) * width];
    for x in VERTICAL_GREEN_MARGIN..width - VERTICAL_GREEN_MARGIN - 1 {
        if matches!(row_phase ^ (x & 1) as i32, 1 | 2) {
            green[x] = maximum_code.min(i32::from(row[x]));
            continue;
        }

        let outer = i32::from(far_above[x - 1])
            + i32::from(far_above[x + 1])
            + i32::from(far_below[x - 1])
            + i32::from(far_below[x + 1]);
        let horizontal = i32::from(row[x - 1]) + i32::from(row[x + 1]);
        let vertical = i32::from(above[x]) + i32::from(below[x]);
        let difference = (((horizontal - (outer >> 1)) >> 1) - outer) >> 3;
        green[x] = ((difference + vertical + (horizontal >> 2)) >> 1).clamp(0, maximum_code);
    }
}

fn filter_horizontal_color(row: &[i32], x: usize, maximum_code: i32) -> i32 {
    let inner = row[x - 1] + row[x + 1];
    let outer = row[x - 2] + row[x + 2];
    maximum_code.min((outer + 4 * inner + 6 * row[x]) >> 3)
}

fn refine_horizontal_green(row: &[i32], x: usize, maximum_code: i32) -> i32 {
    let center = row[x];
    let near = row[x - 1] + row[x + 1];
    let middle = row[x - 2] + row[x + 2];
    let far = row[x - 3] + row[x + 3];
    let outer = row[x - 4] + row[x + 4];
    let edge = row[x - 5] + row[x + 5];
    let center_and_near = center + near;

    // Preserve the signed integer shifts in both stencils before blending.
    let wide_detail = ((((edge + far) >> 1) + middle + near) >> 2) - (outer >> 1);
    let mut wide = (((center_and_near >> 1) + wide_detail + far) >> 2) - (middle >> 1) + 2 * center;
    let narrow_detail = (((far + near) >> 1) - middle + near) >> 2;
    let mut narrow = ((((center_and_near - middle) >> 1) + narrow_detail + center_and_near) >> 2) + center;
    wide = wide.clamp(0, 2 * maximum_code + 1);
    narrow = narrow.clamp(0, 2 * maximum_code + 1);
    (wide + narrow) >> 2
}

/// Shared by the `oracle_tests` of this file and of the `hq_*` files and `high_quality_chroma`:
/// the deterministic frames and the reader for the independent reference data.
#[cfg(test)]
pub(crate) mod oracle_support {

    /// What the output planes hold before a call, to see what the call left untouched.
    pub(crate) const FILL: u16 = 0x1234;
    pub(crate) const SIZES: [(i32, i32); 3] = [(64, 48), (70, 38), (71, 39)];

    /// The linear congruential generator of the oracle.
    pub(crate) struct Lcg(u32);

    impl Lcg {
        pub(crate) fn new(seed: u32) -> Lcg {
            Lcg(seed)
        }

        pub(crate) fn next(&mut self) -> u16 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 16) as u16
        }
    }

    pub(crate) fn u16_words(seed: u32, length: usize, mask: u16) -> Vec<u16> {
        let mut lcg = Lcg::new(seed);
        (0..length).map(|_| lcg.next() & mask).collect()
    }

    pub(crate) fn i16_words(seed: u32, length: usize, shift: u32) -> Vec<i16> {
        let mut lcg = Lcg::new(seed);
        (0..length).map(|_| (lcg.next() as i16) >> shift).collect()
    }

    fn smooth(seed: u32, width: i32, height: i32, noise_mask: u16) -> Vec<u16> {
        let mut lcg = Lcg::new(seed);
        let mut words = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                words.push((4000 + 37 * x + 53 * y + i32::from(lcg.next() & noise_mask)) as u16);
            }
        }
        words
    }

    /// Kind 0: 14-bit noise, 1: 16-bit noise, 2: a ramp with 8 bits of noise, 3: with 6 bits.
    pub(crate) fn plane(kind: i32, seed: u32, width: i32, height: i32) -> Vec<u16> {
        match kind {
            0 => u16_words(seed, (width * height) as usize, 16383),
            1 => u16_words(seed, (width * height) as usize, 65535),
            2 => smooth(seed, width, height, 255),
            _ => smooth(seed, width, height, 63),
        }
    }

    /// One file of the oracle, read front to back.
    pub(crate) struct Expected {
        file_name: String,
        bytes: Vec<u8>,
        position: usize,
        words: usize,
    }

    impl Expected {
        /// `None` (after printing a note) when the oracle has not been run on this machine.
        pub(crate) fn open(file_name: &str) -> Option<Expected> {
            let path = crate::support::test_support::reference_folder("color-hq/out")?.join(file_name);
            let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Cannot read {file_name}: {e}"));
            Some(Expected { file_name: file_name.to_owned(), bytes, position: 0, words: 0 })
        }

        pub(crate) fn expect_u16(&mut self, actual: &[u16], what: &str) {
            for (index, &word) in actual.iter().enumerate() {
                let expected = u16::from_le_bytes([self.bytes[self.position], self.bytes[self.position + 1]]);
                assert_eq!(expected, word, "{}: {what}, word {index}", self.file_name);
                self.position += 2;
            }
            self.words += actual.len();
        }

        pub(crate) fn expect_i16(&mut self, actual: &[i16], what: &str) {
            for (index, &word) in actual.iter().enumerate() {
                let expected = i16::from_le_bytes([self.bytes[self.position], self.bytes[self.position + 1]]);
                assert_eq!(expected, word, "{}: {what}, word {index}", self.file_name);
                self.position += 2;
            }
            self.words += actual.len();
        }

        pub(crate) fn expect_i32(&mut self, actual: i32, what: &str) {
            let expected = i32::from_le_bytes(self.bytes[self.position..self.position + 4].try_into().unwrap());
            assert_eq!(expected, actual, "{}: {what}", self.file_name);
            self.position += 4;
            self.words += 1;
        }

        /// Checks that the whole file was compared.
        pub(crate) fn finish(self) {
            assert_eq!(self.bytes.len(), self.position, "{}: not all of the file was compared", self.file_name);
            println!("{}: {} words identical", self.file_name, self.words);
        }
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::oracle_support::{u16_words, Expected};
    use super::*;

    #[test]
    fn develop_matches_the_oracle() {
        let Some(mut expected) = Expected::open("quick_develop.bin") else { return };
        let mut seed = 1000;
        for (width, height) in [(64, 48), (70, 38)] {
            for red_site in 0..4 {
                for (mask, maximum_code) in [(4095, 4095), (65535, 16383), (4095, 1000), (65535, 65535)] {
                    let bayer = u16_words(seed, (width * height) as usize, mask);
                    seed += 1;
                    let mut rgb = vec![0_u16; bayer.len() * 3];
                    develop(&bayer, width, height, red_site, &mut rgb, &CancellationToken::none(), maximum_code).unwrap();
                    expected.expect_u16(&rgb, &format!("{width}x{height} red site {red_site} maximum {maximum_code}"));
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn develop_with_working_margins_matches_the_oracle() {
        let Some(mut expected) = Expected::open("quick_margins.bin") else { return };
        let mut seed = 2000;
        // Source width and height, the picture, the red site, the maximum code.
        let cases = [
            (64, 48, (5, 3, 40, 32), 0, 4095),
            (64, 48, (0, 0, 64, 48), 1, 4095),
            (64, 48, (16, 8, 32, 32), 2, 4095),
            (64, 48, (1, 1, 62, 46), 3, 16383),
            (70, 38, (3, 2, 60, 30), 0, 4095),
            (70, 38, (68, 36, 2, 2), 1, 4095),
            (70, 38, (0, 1, 70, 36), 2, 4095),
            (2, 2, (0, 0, 2, 2), 3, 4095),
            (3, 5, (1, 1, 2, 4), 0, 4095),
        ];
        for (source_width, source_height, picture, red_site, maximum_code) in cases {
            let mask = if maximum_code == 16383 { 65535 } else { 4095 };
            let bayer = u16_words(seed, (source_width * source_height) as usize, mask);
            seed += 1;
            let mut rgb = vec![0_u16; ((picture.2 + 32) * (picture.3 + 16) * 3) as usize];
            develop_with_working_margins(
                &bayer,
                source_width,
                source_height,
                picture,
                red_site,
                &mut rgb,
                &CancellationToken::none(),
                maximum_code,
            )
            .unwrap();
            expected.expect_u16(&rgb, &format!("{source_width}x{source_height} picture {picture:?}"));
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let none = CancellationToken::none();
        let bayer = vec![0_u16; 16 * 16];
        let mut rgb = vec![0_u16; 16 * 16 * 3];
        assert!(matches!(develop(&bayer, 15, 16, 0, &mut rgb, &none, 4095), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(develop(&bayer, 16, 18, 0, &mut rgb, &none, 4095), Err(Error::Argument(_))));
        assert!(matches!(develop(&bayer, 16, 16, 4, &mut rgb, &none, 4095), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(develop(&bayer, 16, 16, 0, &mut rgb, &none, 0), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(develop(&bayer, 16, 16, 0, &mut rgb[1..], &none, 4095), Err(Error::Argument(_))));
        assert!(matches!(develop(&bayer, 65536, 65536, 0, &mut rgb, &none, 4095), Err(Error::Overflow)));
        assert!(matches!(
            develop_with_working_margins(&bayer, 16, 16, (1, 1, 16, 15), 0, &mut rgb, &none, 4095),
            Err(Error::Argument(_))
        ));

        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(develop(&bayer, 16, 16, 0, &mut rgb, &source.token(), 4095), Err(Error::Cancelled)));
        assert!(matches!(
            develop_with_working_margins(&bayer, 16, 16, (1, 1, 14, 14), 0, &mut vec![0; 46 * 30 * 3], &source.token(), 4095),
            Err(Error::Cancelled)
        ));
    }
}
