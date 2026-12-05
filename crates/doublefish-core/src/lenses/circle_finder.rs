//! Port of src/DoubleFish.Core/Lenses/CircleFinder.cs.
//!
//! Finds the two fisheye image circles in a grayscale picture of a dual fisheye frame. Pure
//! arithmetic on a pixel buffer: no files, no FFmpeg, so it can be tested with made-up pictures.
//!
//! How it works, for each half of the frame separately:
//!
//! 1. **What counts as lit.** The corners of each half lie outside the image circle, so their
//!    brightness is the "black" of this clip (which is not zero for log footage). A pixel is lit
//!    when it is clearly brighter than that.
//! 2. **Edge points.** In every row the first and the last lit pixel, and in every column the top
//!    and the bottom lit pixel, are taken as candidate points on the rim. Only the outer boundary
//!    of the lit area is used, so dark objects inside the picture do not matter.
//! 3. **Robust fit.** Where the scene is dark at the rim those candidates fall inside the circle;
//!    `robust_circle_fitter` ignores them and fits the circle the remaining points agree on.

use super::circle_fit::EdgePoint;
use super::robust_circle_fitter;
use crate::api::{Error, EyeCircle, EyeCircles, Result};
use crate::support::dotnet_math;

/// Corner patches used to measure the black level are this fraction of the half-frame's width
/// and height. Small enough to stay outside any image circle that fits in its half.
const CORNER_PATCH_FRACTION: f64 = 0.05;

/// A pixel must exceed the black level by at least this many grey levels (of 255) to count as lit.
const MIN_CONTRAST_LEVELS: i32 = 8;

/// The lit threshold sits this far up from the black level towards the brightness of the
/// well-lit parts of the picture. Low, because the rim of a fisheye image is dimmer than its middle.
const THRESHOLD_FRACTION_OF_BRIGHT_RANGE: f64 = 0.10;

/// A boundary pixel only counts when this many pixels in a row are lit, so that single noisy
/// pixels outside the circle are not taken for the rim.
const MIN_LIT_RUN_PIXELS: i32 = 3;

/// A circle is only accepted when at least this share of the edge points lies on it.
const MIN_INLIER_SHARE: f64 = 0.25;

/// ...and the points on it must be spread over at least this share of its circumference (0.4 = 144 degrees).
const MIN_ARC_COVERAGE: f64 = 0.40;

/// ...and at least this many points in absolute terms.
const MIN_INLIER_COUNT: i32 = 24;

/// Finds both image circles.
///
/// `gray_pixels` is the brightness of each pixel, 0 to 255, row by row from the top,
/// `width_pixels` values per row with no padding; `width_pixels` is the width of the whole dual
/// fisheye picture.
///
/// Returns the circle in the left half and the circle in the right half, in pixel coordinates of
/// the given picture (origin top-left, y down, a pixel's centre at +0.5).
///
/// # Errors
/// [`Error::CircleNotFound`] when one of the halves shows no plausible circle (too dark, or no
/// round outline); the argument errors for a picture that is too small or a buffer that is.
pub(crate) fn find_circles(gray_pixels: &[u8], width_pixels: i32, height_pixels: i32) -> Result<EyeCircles> {
    let picture = create_picture(gray_pixels, width_pixels, height_pixels)?;
    let half_width_pixels = width_pixels / 2;

    let left = find_circle_in_columns(&picture, 0, half_width_pixels, Some("left"))?;
    let right = find_circle_in_columns(&picture, half_width_pixels, width_pixels - half_width_pixels, Some("right"))?;
    Ok(EyeCircles::new(left, right))
}

pub(crate) fn find_single_circle(gray_pixels: &[u8], width_pixels: i32, height_pixels: i32) -> Result<EyeCircle> {
    find_circle_in_columns(&create_picture(gray_pixels, width_pixels, height_pixels)?, 0, width_pixels, None)
}

fn create_picture(gray_pixels: &[u8], width_pixels: i32, height_pixels: i32) -> Result<GrayPicture<'_>> {
    Error::throw_if_less_than(width_pixels, 32, "widthPixels")?;
    Error::throw_if_less_than(height_pixels, 16, "heightPixels")?;
    if (gray_pixels.len() as i64) < i64::from(width_pixels) * i64::from(height_pixels) {
        return Err(Error::argument("The pixel buffer is smaller than width x height.", "grayPixels"));
    }

    Ok(GrayPicture { pixels: gray_pixels, width_pixels, height_pixels })
}

/// Finds a circle in the full frame or one half of a stereo recording.
fn find_circle_in_columns(
    picture: &GrayPicture<'_>,
    first_column: i32,
    column_count: i32,
    half_name: Option<&str>,
) -> Result<EyeCircle> {
    let region = PictureRegion { first_column, column_count, row_count: picture.height_pixels };
    let region_name = match half_name {
        None => "frame".to_string(),
        Some(half_name) => format!("{half_name} half of the frame"),
    };

    let Some(threshold) = choose_lit_threshold(picture, region) else {
        return Err(Error::CircleNotFound {
            message: format!("The {region_name} is too dark to find its image circle. Try a brighter frame."),
        });
    };

    let edge_points = collect_edge_points(picture, region, threshold);

    // Allowed sizes are generous: from a small circle to one that
    // overflows its half. They only exclude absurd fits.
    let smaller_side = f64::from(region.column_count.min(region.row_count));
    let larger_side = f64::from(region.column_count.max(region.row_count));
    let min_radius_pixels = 0.15 * smaller_side;
    let max_radius_pixels = 1.0 * larger_side;

    // One pixel of slack for a sharp rim, a little more on large
    // pictures where the rim's fall-off spans several pixels.
    let tolerance_pixels = dotnet_math::max(1.0, 0.003 * smaller_side);

    let fit = robust_circle_fitter::fit(&edge_points, tolerance_pixels, min_radius_pixels, max_radius_pixels);
    let required_inliers = MIN_INLIER_COUNT.max((MIN_INLIER_SHARE * edge_points.len() as f64) as i32);
    match fit {
        Some(fit) if fit.inlier_count >= required_inliers && fit.arc_coverage >= MIN_ARC_COVERAGE => Ok(fit.circle),
        _ => Err(Error::CircleNotFound {
            message: format!("No round image circle outline was found in the {region_name}. Try a brighter, evenly lit frame."),
        }),
    }
}

/// Picks the brightness above which a pixel counts as lit, or `None` when the region has too
/// little contrast to tell picture from background.
fn choose_lit_threshold(picture: &GrayPicture<'_>, region: PictureRegion) -> Option<i32> {
    let black_level = measure_corner_black_level(picture, region);
    let bright_level = measure_bright_level(picture, region);
    let bright_range = bright_level - black_level;
    if bright_range < 2 * MIN_CONTRAST_LEVELS {
        return None;
    }

    let above_black =
        MIN_CONTRAST_LEVELS.max((THRESHOLD_FRACTION_OF_BRIGHT_RANGE * f64::from(bright_range)).round_ties_even() as i32);
    Some(black_level + above_black)
}

/// Median brightness of the four corner patches of the region. The median ignores a stray bright
/// pixel or a burnt-in logo in one corner.
fn measure_corner_black_level(picture: &GrayPicture<'_>, region: PictureRegion) -> i32 {
    let patch_width = 2.max((f64::from(region.column_count) * CORNER_PATCH_FRACTION) as i32);
    let patch_height = 2.max((f64::from(region.row_count) * CORNER_PATCH_FRACTION) as i32);
    let last_column_start = region.first_column + region.column_count - patch_width;
    let last_row_start = region.row_count - patch_height;

    let mut histogram = [0_i32; 256];
    add_to_histogram(&mut histogram, picture, region.first_column, 0, patch_width, patch_height);
    add_to_histogram(&mut histogram, picture, last_column_start, 0, patch_width, patch_height);
    add_to_histogram(&mut histogram, picture, region.first_column, last_row_start, patch_width, patch_height);
    add_to_histogram(&mut histogram, picture, last_column_start, last_row_start, patch_width, patch_height);
    percentile_of_histogram(&histogram, 0.50)
}

/// Brightness that the brightest tenth of the region reaches: a measure of "well lit" that a few
/// specular highlights cannot inflate much.
fn measure_bright_level(picture: &GrayPicture<'_>, region: PictureRegion) -> i32 {
    let mut histogram = [0_i32; 256];
    add_to_histogram(&mut histogram, picture, region.first_column, 0, region.column_count, region.row_count);
    percentile_of_histogram(&histogram, 0.90)
}

fn add_to_histogram(
    histogram: &mut [i32; 256],
    picture: &GrayPicture<'_>,
    first_column: i32,
    first_row: i32,
    column_count: i32,
    row_count: i32,
) {
    for row in first_row..first_row + row_count {
        for column in first_column..first_column + column_count {
            histogram[usize::from(picture.get_pixel(column, row))] += 1;
        }
    }
}

/// The smallest brightness such that the given share of all counted pixels is at or below it.
fn percentile_of_histogram(histogram: &[i32; 256], share: f64) -> i32 {
    let total: i64 = histogram.iter().map(|count| i64::from(*count)).sum();
    let target = (total as f64 * share).ceil() as i64;
    let mut seen = 0_i64;
    for (level, count) in histogram.iter().enumerate() {
        seen += i64::from(*count);
        if seen >= target {
            return level as i32;
        }
    }

    histogram.len() as i32 - 1
}

/// Collects the outermost lit positions of every row and column of the region. Positions are the
/// **outer edge** of the boundary pixel (pixel index for a left or top boundary, index + 1 for a
/// right or bottom one), so the fitted radius is not half a pixel short.
///
/// A boundary pixel that touches the border of the region is skipped: the circle is cut off there
/// (by the frame edge or by the neighbouring half), so that pixel says nothing about where the
/// rim is.
fn collect_edge_points(picture: &GrayPicture<'_>, region: PictureRegion, threshold: i32) -> Vec<EdgePoint> {
    let mut points = Vec::new();
    let first_column = region.first_column;
    let last_column = region.first_column + region.column_count - 1;
    let last_row = region.row_count - 1;

    for row in 0..=last_row {
        let pixel_center_y = f64::from(row) + 0.5;
        let is_lit = |column: i32| i32::from(picture.get_pixel(column, row)) > threshold;

        if let Some(left_boundary) = find_first_lit_run(first_column, last_column, 1, is_lit) {
            if left_boundary > first_column {
                points.push(EdgePoint::new(f64::from(left_boundary), pixel_center_y));
            }
        }

        if let Some(right_boundary) = find_first_lit_run(last_column, first_column, -1, is_lit) {
            if right_boundary < last_column {
                points.push(EdgePoint::new(f64::from(right_boundary + 1), pixel_center_y));
            }
        }
    }

    for column in first_column..=last_column {
        let pixel_center_x = f64::from(column) + 0.5;
        let is_lit = |row: i32| i32::from(picture.get_pixel(column, row)) > threshold;

        if let Some(top_boundary) = find_first_lit_run(0, last_row, 1, is_lit) {
            if top_boundary > 0 {
                points.push(EdgePoint::new(pixel_center_x, f64::from(top_boundary)));
            }
        }

        if let Some(bottom_boundary) = find_first_lit_run(last_row, 0, -1, is_lit) {
            if bottom_boundary < last_row {
                points.push(EdgePoint::new(pixel_center_x, f64::from(bottom_boundary + 1)));
            }
        }
    }

    points
}

/// Walks from `start` towards `end` (inclusive) and returns the index where the first run of
/// [`MIN_LIT_RUN_PIXELS`] consecutive lit pixels begins, or `None` when there is none.
fn find_first_lit_run(start: i32, end: i32, step: i32, is_lit: impl Fn(i32) -> bool) -> Option<i32> {
    let mut run_length = 0;
    let mut index = start;
    while if step > 0 { index <= end } else { index >= end } {
        if is_lit(index) {
            run_length += 1;
            if run_length == MIN_LIT_RUN_PIXELS {
                return Some(index - (step * (MIN_LIT_RUN_PIXELS - 1)));
            }
        } else {
            run_length = 0;
        }

        index += step;
    }

    None
}

/// A grayscale picture with (column, row) pixel access for the scanning loops.
#[derive(Clone, Copy)]
struct GrayPicture<'pixels> {
    pixels: &'pixels [u8],
    width_pixels: i32,
    height_pixels: i32,
}

impl GrayPicture<'_> {
    fn get_pixel(&self, column: i32, row: i32) -> u8 {
        self.pixels[((row * self.width_pixels) + column) as usize]
    }
}

/// A vertical band of the picture: full height, a range of columns.
#[derive(Clone, Copy)]
struct PictureRegion {
    first_column: i32,
    column_count: i32,
    row_count: i32,
}
