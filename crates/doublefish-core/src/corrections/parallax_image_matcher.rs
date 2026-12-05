//! Port of src/DoubleFish.Core/Corrections/ParallaxImageMatcher.cs.
//!
//! Cross-checks locally distinctive patches in the two rectified eyes.

use super::{throw_if_cancellation_requested, Result};
use crate::support::dotnet_math;
use crate::CancellationToken;

/// A point of the left rectified eye, its partner in the right one and the weaker of the two correlations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StereoMatch {
    pub(crate) left_x: i32,
    pub(crate) left_y: i32,
    pub(crate) right_x: f64,
    pub(crate) right_y: f64,
    pub(crate) quality: f64,
}

const PATCH_RADIUS: i32 = 6;
const PATCH_WIDTH: i32 = 2 * PATCH_RADIUS + 1;
const PATCH_AREA: i32 = PATCH_WIDTH * PATCH_WIDTH;
const TILE_SIZE: i32 = 24;
const MINIMUM_CORRELATION: f64 = 0.70;

/// `ParallaxImageMatcher.Match`.
pub(crate) fn r#match(
    left: &[f32],
    right: &[f32],
    width: i32,
    height: i32,
    disparity: i32,
    tolerance: i32,
    token: &CancellationToken,
) -> Result<Vec<StereoMatch>> {
    let left_image = Image::new(left, width, height);
    let right_image = Image::new(right, width, height);
    let mut scores = vec![0.0_f64; ((disparity + tolerance + 1) * (2 * tolerance + 1)) as usize];
    let mut matches: Vec<StereoMatch> = Vec::new();
    select_corners(&left_image, disparity, token, |x, y| {
        throw_if_cancellation_requested(token)?;
        let Some(forward) = find_patch(&left_image, x, y, &right_image, -disparity, tolerance, tolerance, &mut scores) else {
            return Ok(());
        };

        let back = find_patch(
            &right_image,
            forward.x.round_ties_even() as i32,
            forward.y.round_ties_even() as i32,
            &left_image,
            -tolerance,
            disparity,
            tolerance,
            &mut scores,
        );
        if let Some(verified) = back {
            if (verified.x - f64::from(x)).abs() <= 1.3 && (verified.y - f64::from(y)).abs() <= 1.3 {
                matches.push(StereoMatch {
                    left_x: x,
                    left_y: y,
                    right_x: forward.x,
                    right_y: forward.y,
                    quality: dotnet_math::min(forward.correlation, verified.correlation),
                });
            }
        }

        Ok(())
    })?;

    Ok(matches)
}

/// The C# iterator `SelectCorners`: calls `corner` for every corner in the order the iterator
/// yields them, with the iterator's own cancellation checks in between.
fn select_corners(
    image: &Image<'_>,
    disparity: i32,
    token: &CancellationToken,
    mut corner: impl FnMut(i32, i32) -> Result<()>,
) -> Result<()> {
    const VERTICAL_MARGIN: i32 = 48;
    const TILE_AREA: usize = (TILE_SIZE * TILE_SIZE) as usize;
    let first_column = disparity.min(image.width / 4);
    let mut corner_scores = [0.0_f64; TILE_AREA];
    let mut row = VERTICAL_MARGIN;
    while row < image.height - VERTICAL_MARGIN {
        throw_if_cancellation_requested(token)?;
        let mut column = first_column;
        while column < image.width - VERTICAL_MARGIN {
            for y in 0..TILE_SIZE {
                for x in 0..TILE_SIZE {
                    corner_scores[(y * TILE_SIZE + x) as usize] = corner_strength(image, column + x, row + y);
                }
            }

            for _ in 0..2 {
                let mut best = 0_usize;
                for index in 1..corner_scores.len() {
                    if corner_scores[index] > corner_scores[best] {
                        best = index;
                    }
                }

                if corner_scores[best] < 1e-5 {
                    break;
                }

                let best_x = best as i32 % TILE_SIZE;
                let best_y = best as i32 / TILE_SIZE;
                corner(column + best_x, row + best_y)?;
                for y in 0.max(best_y - PATCH_RADIUS)..=(TILE_SIZE - 1).min(best_y + PATCH_RADIUS) {
                    for x in 0.max(best_x - PATCH_RADIUS)..=(TILE_SIZE - 1).min(best_x + PATCH_RADIUS) {
                        corner_scores[(y * TILE_SIZE + x) as usize] = 0.0;
                    }
                }
            }

            column += TILE_SIZE;
        }

        row += TILE_SIZE;
    }

    Ok(())
}

fn corner_strength(image: &Image<'_>, x: i32, y: i32) -> f64 {
    let (mut xx, mut yy, mut xy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let pixels = image.pixels;
    for row in y - 2..=y + 2 {
        for column in x - 2..=x + 2 {
            let index = row * image.width + column;
            // Single-precision difference and halving, then widened.
            let dx = f64::from((pixels[(index + 1) as usize] - pixels[(index - 1) as usize]) / 2.0);
            let dy = f64::from((pixels[(index + image.width) as usize] - pixels[(index - image.width) as usize]) / 2.0);
            xx += dx * dx;
            yy += dy * dy;
            xy += dx * dy;
        }
    }

    (xx * yy - xy * xy) / (25.0 * (xx + yy + 1e-6))
}

#[allow(clippy::too_many_arguments)]
fn find_patch(
    source: &Image<'_>,
    x: i32,
    y: i32,
    target: &Image<'_>,
    minimum_dx: i32,
    maximum_dx: i32,
    maximum_dy: i32,
    scores: &mut [f64],
) -> Option<PatchMatch> {
    let mut patch = [0.0_f32; PATCH_AREA as usize];
    let mean = source.patch_mean(x, y);
    let energy = source.patch_energy(x, y);
    if energy < 1e-4 {
        return None;
    }

    for row in 0..PATCH_WIDTH {
        let offset = (y - PATCH_RADIUS + row) * source.width + x - PATCH_RADIUS;
        for column in 0..PATCH_WIDTH {
            patch[(row * PATCH_WIDTH + column) as usize] = (f64::from(source.pixels[(offset + column) as usize]) - mean) as f32;
        }
    }

    let left = PATCH_RADIUS.max(x + minimum_dx);
    let right = (target.width - PATCH_RADIUS - 1).min(x + maximum_dx);
    let top = PATCH_RADIUS.max(y - maximum_dy);
    let bottom = (target.height - PATCH_RADIUS - 1).min(y + maximum_dy);
    let search_width = right - left + 1;
    let (mut best_x, mut best_y) = (0, 0);
    let mut best_score = MINIMUM_CORRELATION;
    for row in top..=bottom {
        for column in left..=right {
            let score = correlate(&patch, energy, target, column, row);
            scores[((row - top) * search_width + column - left) as usize] = score;
            if score > best_score {
                best_score = score;
                best_x = column;
                best_y = row;
            }
        }
    }

    if best_x <= left || best_x >= right || best_y <= top || best_y >= bottom {
        return None;
    }

    for row in top..=bottom {
        for column in left..=right {
            if ((row - best_y).abs() > 3 || (column - best_x).abs() > 3)
                && scores[((row - top) * search_width + column - left) as usize] > best_score - 0.07
            {
                return None;
            }
        }
    }

    let peak = ((best_y - top) * search_width + best_x - left) as usize;
    let search_width = search_width as usize;
    Some(PatchMatch {
        x: f64::from(best_x) + peak_offset(scores[peak - 1], best_score, scores[peak + 1]),
        y: f64::from(best_y) + peak_offset(scores[peak - search_width], best_score, scores[peak + search_width]),
        correlation: best_score,
    })
}

fn peak_offset(before: f64, peak: f64, after: f64) -> f64 {
    let curvature = before - 2.0 * peak + after;
    if curvature < -1e-10 {
        dotnet_math::clamp((before - after) / (2.0 * curvature), -0.5, 0.5)
    } else {
        0.0
    }
}

fn correlate(patch: &[f32; PATCH_AREA as usize], energy: f64, image: &Image<'_>, x: i32, y: i32) -> f64 {
    let target_energy = image.patch_energy(x, y);
    if target_energy < 1e-4 {
        return 0.0;
    }

    // `Vector128.IsHardwareAccelerated` is true on both targets (SSE2 on x64, AdvSIMD on ARM64),
    // so the C# always takes `DotProductVector`; `DotProductScalar` is not ported.
    let covariance = dot_product_vector(patch, image, x, y);
    covariance / (energy * target_energy).sqrt()
}

/// `DotProductVector`: four single-precision running sums, one per lane of a `Vector128<float>`,
/// each taking the products of its column of the three four-sample groups of every patch row in
/// row order (multiply, then add; never fused). The thirteenth sample of each row goes into a
/// double-precision sum of single-precision products. `Vector128.Sum` of .NET 10 adds the lanes
/// in pairs, `(lane0 + lane1) + (lane2 + lane3)`, in single precision; the result is widened and
/// the remainder added.
fn dot_product_vector(patch: &[f32; PATCH_AREA as usize], image: &Image<'_>, x: i32, y: i32) -> f64 {
    let mut dot = [0.0_f32; 4];
    let mut remainder = 0.0_f64;
    for row in 0..PATCH_WIDTH {
        let image_offset = ((y - PATCH_RADIUS + row) * image.width + x - PATCH_RADIUS) as usize;
        let patch_offset = (row * PATCH_WIDTH) as usize;
        let pattern = &patch[patch_offset..patch_offset + PATCH_WIDTH as usize];
        let pixels = &image.pixels[image_offset..image_offset + PATCH_WIDTH as usize];
        // Three four-sample vectors and the last sample cover a patch row.
        for group in 0..3 {
            for lane in 0..4 {
                dot[lane] += pattern[4 * group + lane] * pixels[4 * group + lane];
            }
        }

        remainder += f64::from(pattern[12] * pixels[12]);
    }

    f64::from((dot[0] + dot[1]) + (dot[2] + dot[3])) + remainder
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PatchMatch {
    x: f64,
    y: f64,
    correlation: f64,
}

struct Image<'pixels> {
    pixels: &'pixels [f32],
    width: i32,
    height: i32,
    sum: Vec<f64>,
    square_sum: Vec<f64>,
    integral_stride: i32,
}

impl<'pixels> Image<'pixels> {
    fn new(pixels: &'pixels [f32], width: i32, height: i32) -> Image<'pixels> {
        let integral_stride = width + 1;
        let mut sum = vec![0.0_f64; (integral_stride * (height + 1)) as usize];
        let mut square_sum = vec![0.0_f64; sum.len()];
        let stride = integral_stride as usize;
        for y in 0..height {
            let (mut row_sum, mut row_square_sum) = (0.0_f64, 0.0_f64);
            for x in 0..width {
                let pixel = pixels[(y * width + x) as usize];
                row_sum += f64::from(pixel);
                row_square_sum += f64::from(pixel) * f64::from(pixel);
                let above = (y * integral_stride + x + 1) as usize;
                sum[above + stride] = sum[above] + row_sum;
                square_sum[above + stride] = square_sum[above] + row_square_sum;
            }
        }

        Image { pixels, width, height, sum, square_sum, integral_stride }
    }

    fn patch_mean(&self, x: i32, y: i32) -> f64 {
        self.patch_sum(&self.sum, x, y) / f64::from(PATCH_AREA)
    }

    fn patch_energy(&self, x: i32, y: i32) -> f64 {
        let patch_sum = self.patch_sum(&self.sum, x, y);
        self.patch_sum(&self.square_sum, x, y) - patch_sum * patch_sum / f64::from(PATCH_AREA)
    }

    fn patch_sum(&self, integral: &[f64], x: i32, y: i32) -> f64 {
        let start = (y - PATCH_RADIUS) * self.integral_stride + x - PATCH_RADIUS;
        let end = start + PATCH_WIDTH * self.integral_stride;
        integral[(end + PATCH_WIDTH) as usize] - integral[end as usize] - integral[(start + PATCH_WIDTH) as usize]
            + integral[start as usize]
    }
}
