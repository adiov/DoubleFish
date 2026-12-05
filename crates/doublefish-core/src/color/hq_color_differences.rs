//! Port of src/DoubleFish.Core/Color/HqColorDifferences.cs.
//!
//! The red and blue colour-difference pass of the R5 C full-quality demosaic.
//!
//! The C# also rejects input and output planes that overlap; shared and exclusive slices cannot
//! overlap in Rust, so that check has no counterpart here.

use super::{Error, Result};

/// Interpolates red and blue from the original working Bayer plane and the completed green pass.
/// Both input planes need one pixel of surrounding data around the rectangle (X, Y, width, height).
pub(crate) fn apply(
    bayer: &[u16],
    green: &[u16],
    red: &mut [u16],
    blue: &mut [u16],
    stride: i32,
    rectangle: (i32, i32, i32, i32),
    red_site: i32,
) -> Result<()> {
    if stride < 3
        || bayer.len() % stride as usize != 0
        || green.len() != bayer.len()
        || red.len() != bayer.len()
        || blue.len() != bayer.len()
    {
        return Err(Error::Argument(
            "The working Bayer, red, green, and blue planes must have matching dimensions.".to_string(),
        ));
    }
    if !(0..=3).contains(&red_site) {
        return Err(Error::argument_out_of_range("redSite"));
    }

    let (x, y, width, height) = rectangle;
    if x < 1
        || y < 1
        || width <= 0
        || height <= 0
        || i64::from(x) + i64::from(width) > i64::from(stride) - 1
        || i64::from(y) + i64::from(height) > (bayer.len() / stride as usize) as i64 - 1
    {
        return Err(Error::Argument(
            "The colour differences need one pixel of padding around the rectangle. (Parameter 'rectangle')".to_string(),
        ));
    }

    let stride = stride as usize;
    for row in y as usize..(y + height) as usize {
        for column in x as usize..(x + width) as usize {
            let index = row * stride + column;
            let opposite_axes = ((((row & 1) << 1) | (column & 1)) as i32) ^ red_site;
            red[index] = interpolate(bayer, green, index, stride, opposite_axes);
            blue[index] = interpolate(bayer, green, index, stride, opposite_axes ^ 3);
        }
    }

    Ok(())
}

fn interpolate(bayer: &[u16], green: &[u16], index: usize, stride: usize, opposite_axes: i32) -> u16 {
    if opposite_axes == 0 {
        return bayer[index];
    }

    let difference = match opposite_axes {
        1 => (difference(bayer, green, index - 1) + difference(bayer, green, index + 1)) / 2,
        2 => (difference(bayer, green, index - stride) + difference(bayer, green, index + stride)) / 2,
        _ => {
            (difference(bayer, green, index - stride - 1)
                + difference(bayer, green, index - stride + 1)
                + difference(bayer, green, index + stride - 1)
                + difference(bayer, green, index + stride + 1))
                / 4
        }
    };
    (i32::from(green[index]) + difference).clamp(0, i32::from(u16::MAX)) as u16
}

fn difference(bayer: &[u16], green: &[u16], index: usize) -> i32 {
    i32::from(bayer[index]) - i32::from(green[index])
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{plane, Expected, FILL, SIZES};

    #[test]
    fn apply_matches_the_oracle() {
        let Some(mut expected) = Expected::open("color_differences.bin") else { return };
        let mut seed = 5000;
        for (width, height) in SIZES {
            for whole in [true, false] {
                for red_site in 0..4 {
                    for kind in 0..3 {
                        let rectangle = if whole { (1, 1, width - 2, height - 2) } else { (3, 2, width - 7, height - 5) };
                        let bayer = plane(kind, seed, width, height);
                        let green = plane(kind, seed + 1, width, height);
                        seed += 2;
                        let mut red = vec![FILL; bayer.len()];
                        let mut blue = vec![FILL; bayer.len()];
                        apply(&bayer, &green, &mut red, &mut blue, width, rectangle, red_site).unwrap();
                        let what = format!("{width}x{height} {rectangle:?} red site {red_site} kind {kind}");
                        expected.expect_u16(&red, &format!("red {what}"));
                        expected.expect_u16(&blue, &format!("blue {what}"));
                    }
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let bayer = [0_u16; 5 * 4];
        let green = [0_u16; 5 * 4];
        let mut red = [0_u16; 5 * 4];
        let mut blue = [0_u16; 5 * 4];
        assert!(matches!(apply(&bayer, &green, &mut red, &mut blue, 2, (1, 1, 1, 1), 0), Err(Error::Argument(_))));
        assert!(matches!(apply(&bayer, &green[1..], &mut red, &mut blue, 5, (1, 1, 1, 1), 0), Err(Error::Argument(_))));
        assert!(matches!(
            apply(&bayer, &green, &mut red, &mut blue, 5, (1, 1, 1, 1), 4),
            Err(Error::ArgumentOutOfRange(_))
        ));
        assert!(matches!(apply(&bayer, &green, &mut red, &mut blue, 5, (1, 1, 4, 2), 0), Err(Error::Argument(_))));
        assert!(matches!(apply(&bayer, &green, &mut red, &mut blue, 5, (1, 0, 3, 2), 0), Err(Error::Argument(_))));
        assert!(apply(&bayer, &green, &mut red, &mut blue, 5, (1, 1, 3, 2), 3).is_ok());
    }
}
