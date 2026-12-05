//! Port of src/DoubleFish.Core/Color/HqNoisePyramid.cs.
//!
//! Signed-plane transforms in the original RAW multiscale denoiser.

use super::{Error, Result};

/// Halves a `width` x `height` plane into `destination` (`width / 2` x `height / 2`).
pub(crate) fn reduce(source: &[i16], destination: &mut [i16], width: i32, height: i32) -> Result<()> {
    validate(source.len(), destination.len(), width, height)?;
    let width = width as usize;
    let height = height as usize;
    let reduced_width = width / 2;
    let reduced_height = height / 2;
    for y in 0..reduced_height {
        let row = y * 2;
        let upper = if row >= 2 && row + 2 < height { (row - 2) * width } else { row * width };
        let centre = row * width;
        let lower = if row >= 2 && row + 2 < height { (row + 2) * width } else { centre };
        for x in 0..reduced_width {
            let column = x * 2;
            let mut sum = vertical(source, upper + column, centre + column, lower + column);
            if column >= 2 && column + 2 < width {
                sum = 2 * sum
                    + vertical(source, upper + column - 2, centre + column - 2, lower + column - 2)
                    + vertical(source, upper + column + 2, centre + column + 2, lower + column + 2);
                destination[y * reduced_width + x] = (sum / 16) as i16;
            } else {
                destination[y * reduced_width + x] = (sum / 4) as i16;
            }
        }
    }

    Ok(())
}

/// Doubles a `width / 2` x `height / 2` plane into `destination` (`width` x `height`).
pub(crate) fn expand(source: &[i16], destination: &mut [i16], width: i32, height: i32) -> Result<()> {
    validate(destination.len(), source.len(), width, height)?;
    let width = width as usize;
    let height = height as usize;
    let reduced_width = width / 2;
    let reduced_height = height / 2;
    for y in 0..height {
        let upper = (y / 2).min(reduced_height - 1) * reduced_width;
        let lower = (y + 1) / 2 * reduced_width;
        let row_can_blend = (y + 1) / 2 < reduced_height;
        for x in 0..width {
            if row_can_blend && (x + 1) / 2 < reduced_width {
                let left = x / 2;
                let right = (x + 1) / 2;
                destination[y * width + x] = ((i32::from(source[upper + left])
                    + i32::from(source[upper + right])
                    + i32::from(source[lower + left])
                    + i32::from(source[lower + right]))
                    / 4) as i16;
            } else {
                destination[y * width + x] = source[upper + (x / 2).min(reduced_width - 1)];
            }
        }
    }

    Ok(())
}

fn vertical(source: &[i16], upper: usize, centre: usize, lower: usize) -> i32 {
    i32::from(source[upper]) + 2 * i32::from(source[centre]) + i32::from(source[lower])
}

fn validate(full_length: usize, reduced_length: usize, width: i32, height: i32) -> Result<()> {
    if width < 2
        || height < 2
        || i64::from(width) * i64::from(height) != full_length as i64
        || i64::from(width / 2) * i64::from(height / 2) != reduced_length as i64
    {
        return Err(Error::Argument("Pyramid dimensions must match their full and half-sized storage.".to_string()));
    }

    Ok(())
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{i16_words, Expected};

    #[test]
    fn reduce_and_expand_match_the_oracle() {
        let Some(mut expected) = Expected::open("pyramid.bin") else { return };
        let mut seed = 3000;
        for (width, height) in [(64, 48), (70, 38), (71, 39), (2, 2), (5, 3), (3, 2), (6, 5)] {
            for shift in [0, 3] {
                let reduced_length = ((width / 2) * (height / 2)) as usize;
                let source = i16_words(seed, (width * height) as usize, shift);
                let mut reduced = vec![0_i16; reduced_length];
                reduce(&source, &mut reduced, width, height).unwrap();
                expected.expect_i16(&reduced, &format!("reduce {width}x{height} shift {shift}"));

                let source = i16_words(seed + 1, reduced_length, shift);
                let mut expanded = vec![0_i16; (width * height) as usize];
                expand(&source, &mut expanded, width, height).unwrap();
                expected.expect_i16(&expanded, &format!("expand {width}x{height} shift {shift}"));
                seed += 2;
            }
        }
        expected.finish();
    }

    #[test]
    fn dimensions_are_checked_like_the_original() {
        let mut destination = [0_i16; 4];
        assert!(matches!(reduce(&[0; 16], &mut destination, 1, 16), Err(Error::Argument(_))));
        assert!(matches!(reduce(&[0; 15], &mut destination, 4, 4), Err(Error::Argument(_))));
        assert!(matches!(expand(&[0; 4], &mut [0_i16; 16], 4, 5), Err(Error::Argument(_))));
        assert!(matches!(expand(&[0; 3], &mut [0_i16; 16], 4, 4), Err(Error::Argument(_))));
    }
}
