//! Port of src/DoubleFish.Core/Corrections/StabilizationMatcher.cs.
//!
//! The two-neighbor BOF search for paired eyes and successive R5 C stereo frames.

use super::stabilization_features::{grid, Eye, Feature, GRID_COLUMNS, GRID_ROWS};
use super::{parallel, Error, Result};
use crate::support::cmath;
use crate::CancellationToken;

const EPIPOLAR_THRESHOLD: f64 = std::f64::consts::PI / 180.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Projection {
    pub(crate) epipolar: f64,
    pub(crate) angle: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Link {
    pub(crate) query: i32,
    pub(crate) target: i32,
    pub(crate) distance: i32,
    pub(crate) second_distance: i32,
    pub(crate) ratio: i32,
}

pub(crate) fn match_stereo(
    queries: &Eye,
    targets: &Eye,
    query_projection: &[Projection],
    target_projection: &[Projection],
    cancellation_token: &CancellationToken,
) -> Result<Vec<Link>> {
    if queries.features.len() != query_projection.len() || targets.features.len() != target_projection.len() {
        return Err(Error::argument("Every stereo feature requires an epipolar position.", "queryProjection"));
    }

    r#match(queries, targets, 0.05, query_projection, target_projection, cancellation_token)
}

pub(crate) fn match_temporal(queries: &Eye, targets: &Eye, cancellation_token: &CancellationToken) -> Result<Vec<Link>> {
    r#match(queries, targets, 0.02, &[], &[], cancellation_token)
}

fn r#match(
    queries: &Eye,
    targets: &Eye,
    search_fraction: f64,
    query_projection: &[Projection],
    target_projection: &[Projection],
    cancellation_token: &CancellationToken,
) -> Result<Vec<Link>> {
    if queries.width != targets.width || queries.height != targets.height {
        return Err(Error::argument("Both feature sets must have the same dimensions.", "targets"));
    }

    if queries.features.is_empty() || targets.features.len() < 2 {
        return Ok(Vec::new());
    }

    let search = (f64::from(queries.width.min(queries.height)) * search_fraction) as i32;
    let (_, _, cell_width, cell_height) = grid(queries.width, queries.height);
    let columns = (search + cell_width - 1) / cell_width;
    let rows = (search + cell_height - 1) / cell_height;
    let target_starts = find_cell_starts(&targets.features);
    let stereo = !query_projection.is_empty();
    let best_links = parallel::map_range(0, queries.features.len() as i32, cancellation_token, |query_index| {
        let query = queries.features[query_index as usize];
        let cx = query.cell % GRID_COLUMNS;
        let cy = query.cell / GRID_COLUMNS;
        let mut first_distance = i32::MAX;
        let mut second_distance = i32::MAX;
        let mut best_index = -1_i32;
        let projected_query = if stereo { query_projection[query_index as usize] } else { Projection::default() };
        let query_cosine = if stereo { cmath::cos(projected_query.angle) } else { 0.0 };

        for y in 0.max(cy - rows)..=(GRID_ROWS - 1).min(cy + rows) {
            for x in 0.max(cx - columns)..=(GRID_COLUMNS - 1).min(cx + columns) {
                let cell = (y * GRID_COLUMNS + x) as usize;
                for index in target_starts[cell]..target_starts[cell + 1] {
                    let target = targets.features[index as usize];
                    if (query.x - target.x).abs() > search
                        || (query.y - target.y).abs() > search
                        || (stereo && !accepts_stereo(projected_query, query_cosine, target_projection[index as usize]))
                    {
                        continue;
                    }

                    let different = query.descriptor ^ target.descriptor;
                    // The native weighted split counts the upper word in both lanes at the 64-bit boundary.
                    let distance =
                        2 * (different as u64).count_ones() as i32 + 3 * ((different >> 64) as u64).count_ones() as i32;
                    if distance < first_distance {
                        second_distance = first_distance;
                        first_distance = distance;
                        best_index = index;
                    } else if distance < second_distance {
                        second_distance = distance;
                    }
                }
            }
        }

        Ok(if second_distance < i32::MAX {
            let ratio = 255.min(16 * (second_distance + 3) / (first_distance + 3));
            Some(Link { query: query_index, target: best_index, distance: first_distance, second_distance, ratio })
        } else {
            None
        })
    })?;

    Ok(best_links.into_iter().flatten().collect())
}

fn accepts_stereo(query: Projection, cosine: f64, target: Projection) -> bool {
    query.angle != f64::MAX
        && target.angle != f64::MAX
        && query.angle <= target.angle
        && (cmath::atan(cosine * target.epipolar) - query.epipolar).abs() < EPIPOLAR_THRESHOLD
}

fn find_cell_starts(features: &[Feature]) -> Vec<i32> {
    let mut starts = vec![0_i32; (GRID_COLUMNS * GRID_ROWS + 1) as usize];
    let mut index = 0_usize;
    let last = starts.len() - 1;
    for (cell, start) in starts.iter_mut().enumerate().take(last) {
        *start = index as i32;
        while index < features.len() && features[index].cell == cell as i32 {
            index += 1;
        }
    }

    starts[last] = index as i32;
    starts
}
