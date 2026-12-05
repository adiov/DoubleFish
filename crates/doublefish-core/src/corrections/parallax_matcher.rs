//! Port of src/DoubleFish.Core/Corrections/ParallaxMatcher.cs.
//!
//! The dual-fisheye RENO correspondence filter for the native analysis dimensions.

use super::parallax_detector::{self, Grid, POINTS_PER_CELL};
use super::parallax_feature_grid::ParallaxFeatures;
use super::parallax_reprojection::ParallaxPair;
use super::{parallax_descriptor, parallel, throw_if_cancellation_requested, Result};
use crate::api::SourcePixel;
use crate::CancellationToken;

/// `ParallaxMatcher.Match`; the C# default of `first_luma_row` is 0.
pub(crate) fn r#match(
    luma: &[f32],
    width: i32,
    height: i32,
    grid: Grid,
    cancellation_token: &CancellationToken,
    first_luma_row: i32,
) -> Result<ParallaxFeatures> {
    let half = width / 2;
    let eye_width = half & !15;
    let eye_height = height & !15;
    let cell_count = grid.across * grid.down;
    let (first_row, row_end) = analysis_rows(height, grid.margin_y, grid.down * grid.cell_height);
    let (detection, comparison) =
        parallax_descriptor::prepare_image_rows(luma, width, first_row - first_luma_row, row_end - first_row, cancellation_token)?;
    let local_grid = Grid { margin_y: grid.margin_y - first_row, ..grid };
    let describe = |origin: i32| -> Result<Vec<DescriptorPoint>> {
        Ok(parallax_detector::find(&detection, width, origin, local_grid, cancellation_token, POINTS_PER_CELL, 0.0, false)?
            .into_iter()
            .map(|point| DescriptorPoint {
                x: point.x,
                y: point.y + first_row,
                cell: point.cell,
                bits: parallax_descriptor::describe(&comparison, width, origin + point.x, point.y),
            })
            .collect())
    };
    let queries = describe(0)?;
    let targets = describe(half)?;
    let shorter_side = eye_width.min(eye_height);
    let max_x = (0.15 * f64::from(shorter_side)) as i32;
    let max_y = (0.05 * f64::from(shorter_side)) as i32;

    let nearest: Vec<Link> = parallel::map_range(0, queries.len() as i32, cancellation_token, |index| {
        let query = queries[index as usize];
        let mut first_distance = i32::MAX;
        let mut second_distance = i32::MAX;
        let mut best = DescriptorPoint::default();
        for target in &targets {
            if (query.x - target.x).abs() > max_x || (query.y - target.y).abs() > max_y {
                continue;
            }

            let difference = query.bits ^ target.bits;
            let score = (difference.count_ones() + (difference as u32).count_ones()) as i32;
            if score < first_distance {
                second_distance = first_distance;
                first_distance = score;
                best = *target;
            } else if score < second_distance {
                second_distance = score;
            }
        }

        Ok(if second_distance < i32::MAX {
            let ratio = 255.min(16 * (second_distance + 3) / (first_distance + 3));
            Link { x: query.x, y: query.y, other_x: best.x, other_y: best.y, cell: query.cell, ratio }
        } else {
            Link::default()
        })
    })?;

    let mut x_histogram = DisplacementHistogram::new(eye_width);
    let mut y_histogram = DisplacementHistogram::new(eye_height);
    let mut links: Vec<Option<Vec<Link>>> = vec![None; cell_count.max(0) as usize];
    for link in &nearest {
        if link.ratio != 0 {
            x_histogram.add(link.dx());
            y_histogram.add(link.dy());
            links[link.cell as usize].get_or_insert_with(|| Vec::with_capacity(POINTS_PER_CELL as usize)).push(*link);
        }
    }

    let global_x = x_histogram.mode();
    let global_y = y_histogram.mode();
    let mut observations: Vec<ParallaxPair> = Vec::new();
    for cell in 0..cell_count {
        throw_if_cancellation_requested(cancellation_token)?;
        let Some(bin) = &links[cell as usize] else {
            continue;
        };

        let column = cell % grid.across;
        let include_left = column > 0;
        let include_right = column < grid.across - 1;
        let normalization = POINTS_PER_CELL * (i32::from(include_left) + i32::from(include_right));
        let mut context: Vec<Link> = Vec::with_capacity(3 * POINTS_PER_CELL as usize);
        context.extend_from_slice(bin);
        if include_left {
            if let Some(previous) = &links[cell as usize - 1] {
                context.extend_from_slice(previous);
            }
        }

        if include_right {
            if let Some(next) = &links[cell as usize + 1] {
                context.extend_from_slice(next);
            }
        }

        let mut ordered: Vec<(Link, i32, bool)> = bin.iter().map(|link| score(*link, &context, normalization)).collect();
        // `OrderByDescending` is a stable sort.
        ordered.sort_by(|first, second| second.1.cmp(&first.1));
        for (rank, (link, _, passes)) in ordered.into_iter().enumerate() {
            let x = link.x + global_x;
            let y = link.y + global_y;
            if x >= 16 && x < eye_width - 16 && y >= 16 && y < eye_height - 16 && passes {
                let left = SourcePixel::new(f64::from(half + link.other_x), f64::from(link.other_y), 0.0);
                let right = SourcePixel::new(f64::from(link.x), f64::from(link.y), 0.0);
                observations.push(ParallaxPair::new(left, right, rank as i32));
            }
        }
    }

    Ok(ParallaxFeatures { pairs: observations, cell_count })
}

/// The rows of the frame the matcher reads, as (first, end).
pub(crate) fn analysis_rows(height: i32, margin: i32, feature_height: i32) -> (i32, i32) {
    // Include the whole filter support around feature points on the edge of the grid.
    let halo = parallax_descriptor::image_preparation_halo();
    (0.max(margin - halo), height.min(margin + feature_height + halo))
}

fn score(link: Link, context: &[Link], normalization: i32) -> (Link, i32, bool) {
    let mut ratios_within_two = 0;
    let mut ratios_within_one = 0;
    let mut count_within_one = 0;
    let mut weighted_within_two = 0;
    for candidate in context {
        let motion_distance = square(link.dx() - candidate.dx()) + square(link.dy() - candidate.dy());
        if motion_distance <= 4 {
            ratios_within_two += 24.min(candidate.ratio);
            let point_distance = square(link.x - candidate.x) + square(link.y - candidate.y);
            weighted_within_two += if point_distance <= 1 { 4 } else { 16 };
        }

        if motion_distance <= 1 {
            ratios_within_one += 24.min(candidate.ratio);
            count_within_one += 1;
        }
    }

    // The C# divides by zero (`DivideByZeroException`) for a grid one cell wide; `Match` is only
    // called for grids with more than one column.
    let normalize = |value: i32| 255.min(128 * value / normalization);
    let weight = 16 * normalize(ratios_within_one >> 4) + normalize(ratios_within_two >> 4);
    let narrow = normalize(count_within_one);
    let wide = normalize(weighted_within_two >> 4);
    (link, weight, (narrow >= 9 && link.ratio >= 12) || (narrow >= 6 && link.ratio >= 22) || (wide >= 6 && link.ratio >= 12))
}

fn square(value: i32) -> i32 {
    value * value
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DescriptorPoint {
    x: i32,
    y: i32,
    cell: i32,
    bits: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Link {
    x: i32,
    y: i32,
    other_x: i32,
    other_y: i32,
    cell: i32,
    ratio: i32,
}

impl Link {
    fn dx(&self) -> i32 {
        self.other_x - self.x
    }

    fn dy(&self) -> i32 {
        self.other_y - self.y
    }
}

struct DisplacementHistogram {
    radius: i32,
    bins: Vec<i32>,
}

impl DisplacementHistogram {
    fn new(dimension: i32) -> DisplacementHistogram {
        let radius = (dimension / 2 + 2) / 4;
        DisplacementHistogram { radius, bins: vec![0; (2 * radius + 1) as usize] }
    }

    fn add(&mut self, displacement: i32) {
        // An index outside the bins fails as it does in the C#.
        self.bins[(self.radius + (displacement >> 2)) as usize] += 1;
    }

    fn mode(&self) -> i32 {
        let bins = &self.bins;
        let mut index = 0_usize;
        let mut strength = bins[0];
        for i in 1..bins.len() - 1 {
            let smoothed = (bins[i - 1] + 2 * bins[i] + bins[i + 1]) / 4;
            if smoothed > strength {
                index = i;
                strength = smoothed;
            }
        }

        if bins[bins.len() - 1] > strength {
            index = bins.len() - 1;
        }

        (index as i32 - self.radius) * 4
    }
}
