//! Port of src/DoubleFish.Core/Color/HqGreenInterpolation.cs.
//!
//! The R5 C full-quality green pass.
//!
//! The C# also rejects a green plane that overlaps the Bayer plane; a `&[u16]` and a `&mut [u16]`
//! cannot overlap in Rust, so that check has no counterpart here.

use super::{Error, Result};

const GRADIENT_TRANSITION: i32 = 512;
const CURVATURE_DIVISOR: i32 = 4;
const NOISE_REDUCED_CURVATURE_DIVISOR: i32 = 16384;
const WORKING_WHITE: i32 = 16383;
const DIRECTION_WEIGHT: i32 = 16;

/// Reads the HQ interpolation's encoded working Bayer plane. The requested rectangle
/// (X, Y, width, height) needs two pixels of working-plane padding on every side.
///
/// `noise_reduced` is false in the C# default.
pub(crate) fn apply(
    bayer: &[u16],
    green: &mut [u16],
    stride: i32,
    rectangle: (i32, i32, i32, i32),
    red_site: i32,
    noise_reduced: bool,
) -> Result<()> {
    validate(bayer, green, stride, rectangle, red_site)?;

    let (x, y, width, height) = rectangle;
    let chromatic_parity = ((red_site ^ (red_site >> 1)) & 1) as usize;
    let stride = stride as usize;
    for row in y as usize..(y + height) as usize {
        for column in x as usize..(x + width) as usize {
            let index = row * stride + column;
            green[index] = if ((row ^ column) & 1) == chromatic_parity {
                interpolate(
                    i32::from(bayer[index]),
                    i32::from(bayer[index - 1]),
                    i32::from(bayer[index + 1]),
                    i32::from(bayer[index - 2]),
                    i32::from(bayer[index + 2]),
                    i32::from(bayer[index - stride]),
                    i32::from(bayer[index + stride]),
                    i32::from(bayer[index - stride * 2]),
                    i32::from(bayer[index + stride * 2]),
                    noise_reduced,
                )
            } else {
                bayer[index]
            };
        }
    }

    Ok(())
}

/// Refines the green plane after the red and blue colour differences have been interpolated.
pub(crate) fn refine(
    bayer: &[u16],
    green: &mut [u16],
    stride: i32,
    rectangle: (i32, i32, i32, i32),
    red_site: i32,
) -> Result<()> {
    validate(bayer, green, stride, rectangle, red_site)?;

    let (x, y, width, height) = rectangle;
    let chromatic_parity = ((red_site ^ (red_site >> 1)) & 1) as usize;
    let stride = stride as usize;
    let sample = |index: usize| i32::from(bayer[index]);
    for row in y as usize..(y + height) as usize {
        for column in x as usize..(x + width) as usize {
            let index = row * stride + column;
            let centre = sample(index);
            let left = sample(index - 1);
            let right = sample(index + 1);
            let up = sample(index - stride);
            let down = sample(index + stride);
            let horizontal_curve = (centre * 2) - sample(index - 2) - sample(index + 2);
            let vertical_curve = (centre * 2) - sample(index - stride * 2) - sample(index + stride * 2);
            let difference = (up - down).abs() + vertical_curve.abs() - (left - right).abs() - horizontal_curve.abs();
            let weight =
                if difference.abs() >= GRADIENT_TRANSITION - 1 { DIRECTION_WEIGHT } else { transition_weight(difference) };

            let (average, dominant) = if ((row ^ column) & 1) == chromatic_parity {
                ((left + right + up + down) / 4, ((if difference >= 0 { left + right } else { up + down }) + 1) / 2)
            } else {
                let average = (centre * 4
                    + sample(index - stride - 1)
                    + sample(index - stride + 1)
                    + sample(index + stride - 1)
                    + sample(index + stride + 1))
                    / 8;
                (average, centre)
            };

            green[index] = (average + (((dominant - average) * weight) >> 4)) as u16;
        }
    }

    Ok(())
}

fn validate(bayer: &[u16], green: &[u16], stride: i32, rectangle: (i32, i32, i32, i32), red_site: i32) -> Result<()> {
    if stride < 5 || bayer.len() % stride as usize != 0 || green.len() != bayer.len() {
        return Err(Error::Argument("The working Bayer and green planes must have matching dimensions.".to_string()));
    }
    if !(0..=3).contains(&red_site) {
        return Err(Error::argument_out_of_range("redSite"));
    }

    let (x, y, width, height) = rectangle;
    if x < 2
        || y < 2
        || width <= 0
        || height <= 0
        || i64::from(x) + i64::from(width) > i64::from(stride) - 2
        || i64::from(y) + i64::from(height) > (bayer.len() / stride as usize) as i64 - 2
    {
        return Err(Error::Argument(
            "The green interpolation needs two pixels of Bayer padding around the rectangle. (Parameter 'rectangle')"
                .to_string(),
        ));
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn interpolate(
    centre: i32,
    near_left: i32,
    near_right: i32,
    far_left: i32,
    far_right: i32,
    near_up: i32,
    near_down: i32,
    far_up: i32,
    far_down: i32,
    noise_reduced: bool,
) -> u16 {
    let twice_centre = 2 * centre.min(WORKING_WHITE);
    let horizontal_curve = twice_centre - far_left.min(WORKING_WHITE) - far_right.min(WORKING_WHITE);
    let vertical_curve = twice_centre - far_up.min(WORKING_WHITE) - far_down.min(WORKING_WHITE);
    let horizontal_gradient = (near_left - near_right).abs() + horizontal_curve.abs();
    let vertical_gradient = (near_up - near_down).abs() + vertical_curve.abs();
    let difference = vertical_gradient - horizontal_gradient;
    let horizontal_correction = if noise_reduced {
        horizontal_curve / NOISE_REDUCED_CURVATURE_DIVISOR
    } else {
        horizontal_curve / CURVATURE_DIVISOR
    };
    let vertical_correction =
        if noise_reduced { vertical_curve / NOISE_REDUCED_CURVATURE_DIVISOR } else { vertical_curve / CURVATURE_DIVISOR };
    let horizontal = ((near_left + near_right) / 2 + horizontal_correction).clamp(0, i32::from(u16::MAX));
    let vertical = ((near_up + near_down) / 2 + vertical_correction).clamp(0, i32::from(u16::MAX));
    if difference >= GRADIENT_TRANSITION - 1 {
        return horizontal as u16;
    }
    if -difference >= GRADIENT_TRANSITION - 1 {
        return vertical as u16;
    }

    let weight = DIRECTION_WEIGHT + difference.signum() * transition_weight(difference);
    ((weight * horizontal + (DIRECTION_WEIGHT * 2 - weight) * vertical) / (DIRECTION_WEIGHT * 2)) as u16
}

fn transition_weight(gradient_difference: i32) -> i32 {
    (GRADIENT_TRANSITION / 2 + gradient_difference.abs() * DIRECTION_WEIGHT) / GRADIENT_TRANSITION
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{plane, Expected, FILL, SIZES};

    #[test]
    fn apply_and_refine_match_the_oracle() {
        let Some(mut expected) = Expected::open("green.bin") else { return };
        let mut seed = 6000;
        for (width, height) in SIZES {
            for whole in [true, false] {
                for red_site in 0..4 {
                    for kind in 0..4 {
                        let rectangle = if whole { (2, 2, width - 4, height - 4) } else { (3, 4, width - 8, height - 9) };
                        let bayer = plane(kind, seed, width, height);
                        seed += 1;
                        let what = format!("{width}x{height} {rectangle:?} red site {red_site} kind {kind}");
                        let mut green = vec![FILL; bayer.len()];
                        apply(&bayer, &mut green, width, rectangle, red_site, false).unwrap();
                        expected.expect_u16(&green, &format!("apply {what}"));
                        green.fill(FILL);
                        apply(&bayer, &mut green, width, rectangle, red_site, true).unwrap();
                        expected.expect_u16(&green, &format!("apply noise reduced {what}"));
                        green.fill(FILL);
                        refine(&bayer, &mut green, width, rectangle, red_site).unwrap();
                        expected.expect_u16(&green, &format!("refine {what}"));
                    }
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let bayer = [0_u16; 7 * 6];
        let mut green = [0_u16; 7 * 6];
        assert!(matches!(apply(&bayer, &mut green, 4, (2, 2, 1, 1), 0, false), Err(Error::Argument(_))));
        assert!(matches!(apply(&bayer, &mut green[1..], 7, (2, 2, 1, 1), 0, false), Err(Error::Argument(_))));
        assert!(matches!(apply(&bayer, &mut green, 7, (2, 2, 1, 1), -1, false), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(refine(&bayer, &mut green, 7, (2, 2, 4, 2), 0), Err(Error::Argument(_))));
        assert!(matches!(refine(&bayer, &mut green, 7, (2, 1, 3, 2), 0), Err(Error::Argument(_))));
        assert!(matches!(refine(&bayer, &mut green, 7, (2, 2, 3, 3), 0), Err(Error::Argument(_))));
        assert!(refine(&bayer, &mut green, 7, (2, 2, 3, 2), 3).is_ok());
    }
}
