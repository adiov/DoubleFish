//! Port of src/DoubleFish.Core/Color/HqChromaMedian.cs.
//!
//! The baseline R5 C high-quality 3x3 median of a signed chroma plane.
//!
//! The C# filters most columns with `Vector<short>` and the rest with a scalar loop. Both compute
//! the exact median of the same nine samples (sorted columns, then the median of the highest low,
//! the middle median and the lowest high), so only the scalar meaning is ported: the vector path
//! starts at column 1 at the earliest (column 0 goes through the scalar code, which repeats column
//! zero as its left neighbour), reads the same columns `x - 1 ..= x + width` and writes the same
//! columns `x .. x + width` as the scalar loop, whatever the vector width.
//!
//! The C# also rejects a destination that overlaps the source; a `&[i16]` and a `&mut [i16]`
//! cannot overlap in Rust, so that check has no counterpart here.

use super::{Error, Result};

/// Filters the requested rectangle (X, Y, width, height) of either Cb or Cr into separate storage.
/// The source must include one pixel of padding on each side. Pixels outside the rectangle are
/// untouched.
pub(crate) fn apply(source: &[i16], destination: &mut [i16], stride: i32, rectangle: (i32, i32, i32, i32)) -> Result<()> {
    if stride < 3 || source.len() % stride as usize != 0 || destination.len() != source.len() {
        return Err(Error::Argument(
            "The source and destination chroma planes must have matching dimensions.".to_string(),
        ));
    }

    let (x, y, width, height) = rectangle;
    if x < 1
        || y < 1
        || width <= 0
        || height <= 0
        || i64::from(x) + i64::from(width) > i64::from(stride) - 1
        || i64::from(y) + i64::from(height) > (source.len() / stride as usize) as i64 - 1
    {
        return Err(Error::Argument(
            "The chroma median needs one pixel of padding around the rectangle. (Parameter 'rectangle')".to_string(),
        ));
    }

    let stride = stride as usize;
    for row in y as usize..(y + height) as usize {
        apply_row(
            &source[(row - 1) * stride..row * stride],
            &source[row * stride..(row + 1) * stride],
            &source[(row + 1) * stride..(row + 2) * stride],
            &mut destination[row * stride..(row + 1) * stride],
            x,
            width,
        );
    }

    Ok(())
}

/// Filters the columns `x .. x + width` of one row. Column 0 repeats itself as its left
/// neighbour; the right neighbour of the last column must exist. Nothing happens for a width
/// below 1.
///
/// # Panics
/// When a row is shorter than `x + width + 1` samples or `x` is negative (the C# throws
/// `IndexOutOfRangeException` or `ArgumentOutOfRangeException` there, after having written part
/// of the row).
pub(crate) fn apply_row(above: &[i16], row: &[i16], below: &[i16], destination: &mut [i16], x: i32, width: i32) {
    let end = i64::from(x) + i64::from(width);
    if i64::from(x) < end {
        apply_scalar_row(above, row, below, destination, usize::try_from(x).expect("x is not negative"), width as usize);
    }
}

fn apply_scalar_row(above: &[i16], row: &[i16], below: &[i16], destination: &mut [i16], x: usize, width: usize) {
    let first = x.saturating_sub(1);
    let mut left = sort_column(above[first], row[first], below[first]);
    let mut centre = sort_column(above[x], row[x], below[x]);
    for index in x..x + width {
        let right = sort_column(above[index + 1], row[index + 1], below[index + 1]);
        let highest_low = left.0.max(centre.0).max(right.0);
        let middle = median(left.1, centre.1, right.1);
        let lowest_high = left.2.min(centre.2).min(right.2);
        destination[index] = median(highest_low, middle, lowest_high);
        left = centre;
        centre = right;
    }
}

/// The three samples as (low, middle, high).
fn sort_column(a: i16, b: i16, c: i16) -> (i16, i16, i16) {
    let low = a.min(b);
    let high = a.max(b);
    (low.min(c), low.max(high.min(c)), high.max(c))
}

fn median(a: i16, b: i16, c: i16) -> i16 {
    a.min(b).max(a.max(b).min(c))
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{i16_words, Expected, FILL};

    /// The oracle ran with `Vector<short>.Count` 16, so its rows wider than 16 columns went through
    /// the vector path of the C# and the others through its scalar path.
    #[test]
    fn apply_and_apply_row_match_the_oracle() {
        let Some(mut expected) = Expected::open("median.bin") else { return };
        let mut seed = 4000;
        // Stride, rows, rectangle.
        let cases = [
            (64, 48, (1, 1, 62, 46)),
            (64, 48, (3, 5, 20, 7)),
            (70, 38, (1, 1, 68, 36)),
            (70, 38, (2, 3, 65, 30)),
            (71, 39, (1, 1, 69, 37)),
            (5, 3, (1, 1, 3, 1)),
            (3, 3, (1, 1, 1, 1)),
            (40, 6, (1, 2, 33, 3)),
            (40, 6, (5, 1, 17, 4)),
        ];
        for (stride, rows, rectangle) in cases {
            for shift in [0, 4] {
                let source = i16_words(seed, (stride * rows) as usize, shift);
                seed += 1;
                let mut destination = vec![FILL as i16; source.len()];
                apply(&source, &mut destination, stride, rectangle).unwrap();
                expected.expect_i16(&destination, &format!("apply {stride}x{rows} {rectangle:?} shift {shift}"));
            }
        }

        const STRIDE: usize = 71;
        let rows = [
            (0, 69),
            (0, 70),
            (1, 5),
            (3, 16),
            (0, 3),
            (0, 1),
            (1, 1),
            (0, 8),
            (0, 9),
            (0, 16),
            (0, 17),
            (0, 32),
            (0, 33),
            (0, 34),
            (2, 17),
            (5, 33),
            (7, 63),
            (1, 69),
            (0, 0),
        ];
        for (x, width) in rows {
            let source = i16_words(seed, 3 * STRIDE, 0);
            seed += 1;
            let mut destination = vec![FILL as i16; STRIDE];
            apply_row(&source[..STRIDE], &source[STRIDE..2 * STRIDE], &source[2 * STRIDE..], &mut destination, x, width);
            expected.expect_i16(&destination, &format!("apply_row x {x} width {width}"));
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let source = [0_i16; 5 * 4];
        let mut destination = [0_i16; 5 * 4];
        assert!(matches!(apply(&source, &mut destination, 2, (1, 1, 1, 1)), Err(Error::Argument(_))));
        assert!(matches!(apply(&source, &mut destination, 3, (1, 1, 1, 1)), Err(Error::Argument(_))));
        assert!(matches!(apply(&source, &mut destination[1..], 5, (1, 1, 1, 1)), Err(Error::Argument(_))));
        assert!(matches!(apply(&source, &mut destination, 5, (0, 1, 3, 2)), Err(Error::Argument(_))));
        assert!(matches!(apply(&source, &mut destination, 5, (1, 1, 4, 2)), Err(Error::Argument(_))));
        assert!(matches!(apply(&source, &mut destination, 5, (1, 1, 3, 3)), Err(Error::Argument(_))));
        assert!(apply(&source, &mut destination, 5, (1, 1, 3, 2)).is_ok());
    }
}
