//! Port of src/DoubleFish.Core/Corrections/ParallaxFeatureGrid.cs.
//!
//! Finds ranked feature pairs in the original fisheye images.

use std::cmp::Ordering;

use rayon::prelude::*;

use super::parallax_detector::{Grid, POINTS_PER_CELL};
use super::parallax_reprojection::ParallaxPair;
use super::{parallax_descriptor, parallax_matcher, throw_if_cancellation_requested, Error, Result};
use crate::api::{FactoryLensModel, SourcePixel, ViewerEye};
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ParallaxFeatures {
    pub(crate) pairs: Vec<ParallaxPair>,
    pub(crate) cell_count: i32,
}

impl ParallaxFeatures {
    /// The two highest ranked correspondences per grid cell, as used in the fit's match count.
    pub(crate) fn matched_points(&self) -> Vec<[SourcePixel; 2]> {
        self.pairs.iter().filter(|pair| (0..=1).contains(&pair.rank)).map(|pair| [pair.left, pair.right]).collect()
    }
}

const MAX_FEATURES_PER_CELL: i32 = POINTS_PER_CELL;
const DESCRIPTOR_BITS: i32 = parallax_descriptor::BIT_COUNT;

/// `ParallaxFeatureGrid.Match`; the C# default of `first_luma_row` is 0.
pub(crate) fn r#match(
    source: &[f32],
    width: i32,
    height: i32,
    native: &FactoryLensModel,
    cancellation_token: &CancellationToken,
    first_luma_row: i32,
) -> Result<ParallaxFeatures> {
    throw_if_cancellation_requested(cancellation_token)?;
    let x_scale = f64::from(width) / f64::from(native.frame_width_pixels);
    let y_scale = f64::from(height) / f64::from(native.frame_height_pixels);
    let half = width / 2;
    let region_width = half & !15;
    let region_height = height & !15;
    let grid = feature_grid(region_width, region_height, x_scale, y_scale);
    if grid.across == 0 || grid.down == 0 {
        return Ok(ParallaxFeatures { pairs: Vec::new(), cell_count: 0 });
    }

    if x_scale == 1.0 && y_scale == 1.0 && grid.across > 1 {
        return parallax_matcher::r#match(source, width, height, grid, cancellation_token, first_luma_row);
    }

    Error::throw_if_not_equal(first_luma_row, 0, "firstLumaRow")?;

    let cell_count = grid.across * grid.down;
    let blurred = blur(source, width, height, cancellation_token)?;
    let detection = Detection { width, region_width, region_height, grid, x_scale, y_scale, native, cancellation_token };
    let in_left = detection.detect(half, ViewerEye::Left, &blurred)?;
    let in_right = detection.detect(0, ViewerEye::Right, &blurred)?;
    let mut ranked: Vec<RankedMatch> = Vec::new();
    let max_x = 0.15 * f64::from(height);
    let max_y = 0.05 * f64::from(height);
    for (index, left) in in_left.iter().enumerate() {
        throw_if_cancellation_requested(cancellation_token)?;
        let (best, score) = find_match(left, &in_right, max_x, max_y);
        if best >= 0 && find_match(&in_right[best as usize], &in_left, max_x, max_y).0 == index as i32 {
            let right = &in_right[best as usize];
            let correlation = patch_correlation(&blurred, width, half, left, right);
            if correlation >= 0.82 {
                ranked.push(RankedMatch { left: *left, right: *right, distance: score, correlation });
            }
        }
    }

    let mut pairs: Vec<ParallaxPair> = Vec::with_capacity(ranked.len().min((cell_count * 2).max(0) as usize));
    // `GroupBy` keeps the cells in the order of their first match and the matches of a cell in order.
    let mut cells: Vec<(i32, Vec<RankedMatch>)> = Vec::new();
    for pair in &ranked {
        match cells.iter_mut().find(|(cell, _)| *cell == pair.left.cell) {
            Some((_, matches)) => matches.push(*pair),
            None => cells.push((pair.left.cell, vec![*pair])),
        }
    }

    for (_, mut cell) in cells {
        // `OrderByDescending(Correlation).ThenBy(Distance)` is one stable sort.
        cell.sort_by(|first, second| {
            second.correlation.partial_cmp(&first.correlation).unwrap_or(Ordering::Equal).then(first.distance.cmp(&second.distance))
        });
        for (rank, pair) in cell.iter().take(2).enumerate() {
            let left =
                SourcePixel::new((f64::from(half) + pair.left.x + 0.5) / x_scale, (pair.left.y + 0.5) / y_scale, 0.0);
            let right = SourcePixel::new((pair.right.x + 0.5) / x_scale, (pair.right.y + 0.5) / y_scale, 0.0);
            pairs.push(ParallaxPair::new(left, right, rank as i32));
        }
    }

    Ok(ParallaxFeatures { pairs, cell_count })
}

/// What the local function `Detect` of the C# `Match` captures.
struct Detection<'a> {
    width: i32,
    region_width: i32,
    region_height: i32,
    grid: Grid,
    x_scale: f64,
    y_scale: f64,
    native: &'a FactoryLensModel,
    cancellation_token: &'a CancellationToken,
}

impl Detection<'_> {
    fn detect(&self, start_column: i32, eye: ViewerEye, image: &[f32]) -> Result<Vec<Feature>> {
        let Grid { margin_x, margin_y, cell_width, cell_height, across, down } = self.grid;
        let width = self.width;
        let region_width = self.region_width;
        let columns = across * cell_width;
        let rows = down * cell_height;
        let cell_count = across * down;
        let mut features: Vec<Feature> = Vec::with_capacity((MAX_FEATURES_PER_CELL * cell_count) as usize);
        let mut peaks: Vec<Option<Vec<Peak>>> = vec![None; cell_count as usize];
        let mut response = vec![0_f32; (region_width * self.region_height) as usize];
        let at = |index: i32| image[index as usize];
        for y in margin_y - 1..=margin_y + rows {
            throw_if_cancellation_requested(self.cancellation_token)?;
            for x in margin_x - 1..=margin_x + columns {
                let index = y * width + x + start_column;
                let centre = at(index);
                let xx = at(index - 1) + at(index + 1) - 2.0 * centre;
                let yy = at(index - width) + at(index + width) - 2.0 * centre;
                let xy = (at(index + width + 1) - at(index + width - 1) - at(index - width + 1) + at(index - width - 1)) / 4.0;
                response[(y * region_width + x) as usize] = xx * yy - xy * xy;
            }
        }

        let stride = region_width as usize;
        for y in margin_y..margin_y + rows {
            throw_if_cancellation_requested(self.cancellation_token)?;
            for x in margin_x..margin_x + columns {
                let index = (y * region_width + x) as usize;
                let value = response[index];
                if value <= 0.0 || !is_peak(&response, index, stride) {
                    continue;
                }

                let cell = ((y - margin_y) / cell_height) * across + (x - margin_x) / cell_width;
                let best = peaks[cell as usize].get_or_insert_with(|| Vec::with_capacity(MAX_FEATURES_PER_CELL as usize));
                if best.len() as i32 == MAX_FEATURES_PER_CELL {
                    let mut weakest = 0;
                    for i in 1..best.len() {
                        if best[i].strength < best[weakest].strength {
                            weakest = i;
                        }
                    }

                    if value <= best[weakest].strength {
                        continue;
                    }

                    best.remove(weakest);
                }

                best.push(Peak {
                    x: f64::from(x) + peak_offset(response[index - 1], value, response[index + 1]),
                    y: f64::from(y) + peak_offset(response[index - stride], value, response[index + stride]),
                    strength: value,
                });
            }
        }

        for (cell, positions) in peaks.iter().enumerate() {
            let Some(positions) = positions else {
                continue;
            };

            for peak in positions {
                let descriptor =
                    describe(image, width, f64::from(start_column) + peak.x, peak.y, self.x_scale, self.y_scale);
                // The local function `AddFeature` of the C#.
                let (x, y) = (peak.x, peak.y);
                let Some((longitude, latitude)) = self.native.try_unproject_from_source(
                    eye,
                    (f64::from(start_column) + x + 0.5) / self.x_scale,
                    (y + 0.5) / self.y_scale,
                ) else {
                    continue;
                };

                // Keep a broad window for the independent matching fallback.
                let vertical = cmath::tan(latitude * std::f64::consts::PI / 180.0);
                let beta =
                    cmath::atan2(vertical, cmath::cos(longitude * std::f64::consts::PI / 180.0)) * 180.0 / std::f64::consts::PI;
                features.push(Feature { x, y, epipolar_row: beta, cell: cell as i32, descriptor });
            }
        }

        Ok(features)
    }
}

/// The rows of a native-size frame the analysis reads, as (first, end).
pub(crate) fn native_analysis_rows(width: i32, height: i32) -> (i32, i32) {
    let grid = feature_grid((width / 2) & !15, height & !15, 1.0, 1.0);
    if grid.across > 1 && grid.down > 0 {
        parallax_matcher::analysis_rows(height, grid.margin_y, grid.down * grid.cell_height)
    } else {
        (0, height)
    }
}

pub(crate) fn feature_grid(region_width: i32, region_height: i32, x_scale: f64, y_scale: f64) -> Grid {
    // AutoCalibLib applies each percentage to both sides of its cropped
    // eye image, with a minimum of half the descriptor patch plus eight.
    let margin_x = 2.max((20.0 * x_scale).ceil() as i32).max(region_width / 100);
    let margin_y = 2.max((20.0 * y_scale).ceil() as i32).max(region_height / 5);
    let cell_width = 1.max((200.0 * x_scale).round_ties_even() as i32);
    let cell_height = 1.max((400.0 * y_scale).round_ties_even() as i32);
    let across = 0.max(region_width - 2 * margin_x) / cell_width;
    let down = 0.max(region_height - 2 * margin_y) / cell_height;
    Grid { margin_x, margin_y, cell_width, cell_height, across, down }
}

/// Returns (index of the match or -1, its descriptor distance).
fn find_match(feature: &Feature, candidates: &[Feature], max_x: f64, max_y: f64) -> (i32, i32) {
    let mut best = -1_i32;
    let mut distance = DESCRIPTOR_BITS + 1;
    let mut second = DESCRIPTOR_BITS + 1;
    for (index, other) in candidates.iter().enumerate() {
        if (other.x - feature.x).abs() > max_x
            || (other.y - feature.y).abs() > max_y
            || (other.epipolar_row - feature.epipolar_row).abs() > 4.0
        {
            continue;
        }

        let mismatch = (other.descriptor ^ feature.descriptor).count_ones() as i32;
        if mismatch < distance {
            second = distance;
            distance = mismatch;
            best = index as i32;
        } else if mismatch < second {
            second = mismatch;
        }
    }

    (if distance <= 22 && distance + 3 < second && distance * 5 < second * 4 { best } else { -1 }, distance)
}

fn is_peak(responses: &[f32], index: usize, stride: usize) -> bool {
    let peak = responses[index];
    peak > responses[index - stride - 1]
        && peak > responses[index - stride]
        && peak > responses[index - stride + 1]
        && peak > responses[index - 1]
        && peak >= responses[index + 1]
        && peak >= responses[index + stride - 1]
        && peak >= responses[index + stride]
        && peak >= responses[index + stride + 1]
}

fn patch_correlation(image: &[f32], width: i32, half: i32, left: &Feature, right: &Feature) -> f64 {
    const RADIUS: i32 = 4;
    const COUNT: f64 = ((2 * RADIUS + 1) * (2 * RADIUS + 1)) as f64;
    let (mut sum_left, mut sum_right, mut left_energy, mut right_energy, mut product) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for y in -RADIUS..=RADIUS {
        for x in -RADIUS..=RADIUS {
            let a = f64::from(sample(image, width, f64::from(half) + left.x + f64::from(x), left.y + f64::from(y)));
            let b = f64::from(sample(image, width, right.x + f64::from(x), right.y + f64::from(y)));
            sum_left += a;
            sum_right += b;
            left_energy += a * a;
            right_energy += b * b;
            product += a * b;
        }
    }

    let denominator = (left_energy - sum_left * sum_left / COUNT) * (right_energy - sum_right * sum_right / COUNT);
    if denominator > 0.0 {
        (product - sum_left * sum_right / COUNT) / denominator.sqrt()
    } else {
        0.0
    }
}

fn peak_offset(before: f32, peak: f32, after: f32) -> f64 {
    let curvature = f64::from(before + after - 2.0 * peak);
    if curvature < 0.0 {
        dotnet_math::clamp(f64::from(before - after) / (2.0 * curvature), -0.5, 0.5)
    } else {
        0.0
    }
}

fn blur(image: &[f32], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
    let mut horizontal = vec![0_f32; image.len()];
    let mut blurred = vec![0_f32; image.len()];
    let stride = width as usize;
    for_rows(&mut horizontal, stride, 0, height, cancellation_token, |y, row| {
        let start = y * stride;
        for column in 2..stride.saturating_sub(2) {
            let index = start + column;
            row[column] =
                (image[index - 2] + 4.0 * image[index - 1] + 6.0 * image[index] + 4.0 * image[index + 1] + image[index + 2])
                    / 16.0;
        }
    })?;
    let horizontal: &[f32] = &horizontal;
    for_rows(&mut blurred, stride, 2, height - 2, cancellation_token, |y, row| {
        let start = y * stride;
        for (column, output) in row.iter_mut().enumerate() {
            let index = start + column;
            *output = (horizontal[index - 2 * stride]
                + 4.0 * horizontal[index - stride]
                + 6.0 * horizontal[index]
                + 4.0 * horizontal[index + stride]
                + horizontal[index + 2 * stride])
                / 16.0;
        }
    })?;
    Ok(blurred)
}

/// `Parallel.For(first, end, options, y => ...)` over the rows of a plane, each row writing only
/// its own stretch. Rows outside the plane fail as an index outside the array does in the C#.
fn for_rows<F>(
    plane: &mut [f32],
    width: usize,
    first: i32,
    end: i32,
    cancellation_token: &CancellationToken,
    body: F,
) -> Result<()>
where
    F: Fn(usize, &mut [f32]) + Send + Sync,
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

fn describe(source: &[f32], stride: i32, x: f64, y: f64, x_scale: f64, y_scale: f64) -> u64 {
    let pattern = parallax_descriptor::pattern();
    let mut bits = 0_u64;
    let mut previous =
        sample(source, stride, x + f64::from(pattern[0].0) * x_scale, y + f64::from(pattern[0].1) * y_scale);
    for bit in 0..DESCRIPTOR_BITS as usize {
        let (dx, dy) = pattern[bit + 1];
        let current = sample(source, stride, x + f64::from(dx) * x_scale, y + f64::from(dy) * y_scale);
        if previous <= current {
            bits |= 1_u64 << bit;
        }

        previous = current;
    }

    bits
}

fn sample(source: &[f32], stride: i32, x: f64, y: f64) -> f32 {
    let xi = x as i32;
    let yi = y as i32;
    let tx = (x - f64::from(xi)) as f32;
    let ty = (y - f64::from(yi)) as f32;
    let index = (yi * stride + xi) as usize;
    let stride = stride as usize;
    let top = source[index] + tx * (source[index + 1] - source[index]);
    let bottom = source[index + stride] + tx * (source[index + stride + 1] - source[index + stride]);
    top + ty * (bottom - top)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Peak {
    x: f64,
    y: f64,
    strength: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Feature {
    x: f64,
    y: f64,
    epipolar_row: f64,
    cell: i32,
    descriptor: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RankedMatch {
    left: Feature,
    right: Feature,
    distance: i32,
    correlation: f64,
}
