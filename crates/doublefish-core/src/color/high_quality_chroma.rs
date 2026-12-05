//! Port of src/DoubleFish.Core/Color/HighQualityChroma.cs.
//!
//! Forms the luma and signed chroma planes used after full-quality R5 C demosaicing.
//!
//! The C# also rejects outputs that overlap each other or an input ("The luma and chroma outputs
//! require separate storage."); exclusive slices cannot overlap anything in Rust, so that check
//! has no counterpart here.

use super::{Error, Result};

/// Reads the padded working Bayer plane and refined red, green, and blue planes. The Bayer phase
/// at the plane origin must be GRBG. The caller provides two pixels of Bayer padding on every
/// side of the rectangle (X, Y, width, height), including zero-filled rows at sensor boundaries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply(
    bayer: &[u16],
    red: &[u16],
    green: &[u16],
    blue: &[u16],
    y: &mut [u16],
    cb: &mut [i16],
    cr: &mut [i16],
    stride: i32,
    rectangle: (i32, i32, i32, i32),
) -> Result<()> {
    let length = bayer.len();
    if stride < 5
        || length % stride as usize != 0
        || red.len() != length
        || green.len() != length
        || blue.len() != length
        || y.len() != length
        || cb.len() != length
        || cr.len() != length
    {
        return Err(Error::Argument("The Bayer, RGB, and YCbCr planes must have matching dimensions.".to_string()));
    }

    let (x_start, y_start, width, height) = rectangle;
    if x_start < 2
        || y_start < 2
        || width <= 0
        || height <= 0
        || i64::from(x_start) + i64::from(width) > i64::from(stride) - 2
        || i64::from(y_start) + i64::from(height) > (length / stride as usize) as i64 - 2
    {
        return Err(Error::Argument(
            "The chroma calculation needs two Bayer pixels around the rectangle. (Parameter 'rectangle')".to_string(),
        ));
    }

    let stride = stride as usize;
    for row in y_start as usize..(y_start + height) as usize {
        for column in x_start as usize..(x_start + width) as usize {
            let index = row * stride + column;
            let phase = ((row & 1) << 1) | (column & 1);
            y[index] =
                ((i32::from(red[index]) * 1224 + i32::from(green[index]) * 2404 + i32::from(blue[index]) * 468) >> 12) as u16;
            (cb[index], cr[index]) = get_chroma(bayer, index, stride, phase);
        }
    }

    Ok(())
}

/// (Cb, Cr) of one pixel.
fn get_chroma(bayer: &[u16], i: usize, stride: usize, phase: usize) -> (i16, i16) {
    let sample = |index: usize| i32::from(bayer[index]);
    let upper = i - stride;
    let lower = i + stride;
    let far_upper = upper - stride;
    let far_lower = lower + stride;
    let centre = sample(i);
    let left = sample(i - 1);
    let right = sample(i + 1);
    let up = sample(upper);
    let down = sample(lower);
    let horizontal_near = left + right;
    let vertical_near = up + down;
    let horizontal_far = sample(i - 2) + sample(i + 2);
    let vertical_far = sample(far_upper) + sample(far_lower);
    let corner_sum = sample(far_upper - 2) + sample(far_upper + 2) + sample(far_lower - 2) + sample(far_lower + 2);
    let diagonal_sum = sample(upper - 1) + sample(upper + 1) + sample(lower - 1) + sample(lower + 1);
    let horizontal = (6 * horizontal_near
        + sample(far_upper - 1)
        + sample(far_upper + 1)
        + sample(far_lower - 1)
        + sample(far_lower + 1))
        >> 4;
    let vertical =
        (6 * vertical_near + sample(upper - 2) + sample(upper + 2) + sample(lower - 2) + sample(lower + 2)) >> 4;
    let same_color = (6 * (horizontal_far + vertical_far + 6 * centre) + corner_sum) >> 6;
    let diagonal = diagonal_sum >> 2;
    let horizontal_gradient = (2 * centre - horizontal_far).abs() + (left - right).abs();
    let vertical_gradient = (2 * centre - vertical_far).abs() + (up - down).abs();
    let base_green =
        if phase == 0 || phase == 3 { (diagonal_sum + 4 * centre) >> 3 } else { (horizontal_near + vertical_near) >> 2 };

    let (red, blue, mut green_for_red, mut green_for_blue) = match phase {
        0 => (horizontal, vertical, diagonal, same_color),
        1 => (same_color, diagonal, vertical, horizontal),
        2 => (diagonal, same_color, horizontal, vertical),
        _ => (vertical, horizontal, same_color, diagonal),
    };
    if horizontal_gradient > vertical_gradient {
        (green_for_red, green_for_blue) = (green_for_blue, green_for_red);
    }

    let mut red_difference = red - green_for_red;
    let mut blue_difference = blue - green_for_blue;
    let red_base_difference = red - base_green;
    let blue_base_difference = blue - base_green;
    if red_base_difference.abs() + blue_base_difference.abs() <= red_difference.abs() + blue_difference.abs() {
        red_difference = select_difference(red_difference, red - green_for_blue, red_base_difference);
        blue_difference = select_difference(blue_difference, blue - green_for_red, blue_base_difference);
    }

    let cb = (2048 * blue_difference - 691 * red_difference + base_green) / 4096;
    let cr = (2048 * red_difference - 333 * blue_difference + base_green) / 4096;
    (
        cb.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
        cr.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
    )
}

fn select_difference(mut preferred: i32, alternate: i32, base_difference: i32) -> i32 {
    if alternate.abs() < preferred.abs() {
        preferred = alternate;
    }
    if base_difference.abs() <= preferred.abs() { base_difference } else { preferred }
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{plane, Expected, FILL, SIZES};

    #[test]
    fn apply_matches_the_oracle() {
        let Some(mut expected) = Expected::open("chroma.bin") else { return };
        let mut seed = 7000;
        for (width, height) in SIZES {
            for whole in [true, false] {
                for kind in 0..4 {
                    let rectangle = if whole { (2, 2, width - 4, height - 4) } else { (3, 4, width - 8, height - 9) };
                    let bayer = plane(kind, seed, width, height);
                    let red = plane(kind, seed + 1, width, height);
                    let green = plane(kind, seed + 2, width, height);
                    let blue = plane(kind, seed + 3, width, height);
                    seed += 4;
                    let mut y = vec![FILL; bayer.len()];
                    let mut cb = vec![FILL as i16; bayer.len()];
                    let mut cr = vec![FILL as i16; bayer.len()];
                    apply(&bayer, &red, &green, &blue, &mut y, &mut cb, &mut cr, width, rectangle).unwrap();
                    let what = format!("{width}x{height} {rectangle:?} kind {kind}");
                    expected.expect_u16(&y, &format!("y {what}"));
                    expected.expect_i16(&cb, &format!("cb {what}"));
                    expected.expect_i16(&cr, &format!("cr {what}"));
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let plane = [0_u16; 7 * 6];
        let mut y = [0_u16; 7 * 6];
        let mut cb = [0_i16; 7 * 6];
        let mut cr = [0_i16; 7 * 6];
        assert!(matches!(
            apply(&plane, &plane, &plane, &plane, &mut y, &mut cb, &mut cr, 4, (2, 2, 1, 1)),
            Err(Error::Argument(_))
        ));
        assert!(matches!(
            apply(&plane, &plane, &plane, &plane, &mut y, &mut cb[1..], &mut cr, 7, (2, 2, 1, 1)),
            Err(Error::Argument(_))
        ));
        assert!(matches!(
            apply(&plane, &plane, &plane, &plane, &mut y, &mut cb, &mut cr, 7, (2, 2, 4, 2)),
            Err(Error::Argument(_))
        ));
        assert!(apply(&plane, &plane, &plane, &plane, &mut y, &mut cb, &mut cr, 7, (2, 2, 3, 2)).is_ok());
    }
}
