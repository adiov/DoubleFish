//! Port of src/DoubleFish.Core/Corrections/StabilizationRanking.cs.
//!
//! Ranks image correspondences by the configured BOF neighborhood support scores.

use super::stabilization_features::{Eye, GRID_COLUMNS, GRID_ROWS, POINTS_PER_CELL};
use super::stabilization_matcher::Link;
use super::{parallel, Result};
use crate::CancellationToken;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RankedLink {
    pub(crate) r#match: Link,
    pub(crate) wide_score: i32,
    pub(crate) narrow_score: i32,
    pub(crate) nearby_count: i32,
    pub(crate) support_score: i32,
    pub(crate) rank: i32,
}

impl RankedLink {
    pub(crate) fn sort_score(&self) -> i32 {
        16 * self.narrow_score + self.wide_score
    }
}

#[derive(Clone, Copy, Default)]
struct MotionSample {
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
}

pub(crate) fn rank(
    queries: &Eye,
    targets: &Eye,
    links: &[Link],
    cancellation_token: &CancellationToken,
) -> Result<Vec<RankedLink>> {
    let mut starts = vec![0_i32; (GRID_COLUMNS * GRID_ROWS + 1) as usize];
    let mut positions = vec![MotionSample::default(); links.len()];
    let mut index = 0_usize;
    let cell_count = starts.len() - 1;
    for (cell, start) in starts.iter_mut().enumerate().take(cell_count) {
        *start = index as i32;
        while index < links.len() && queries.features[links[index].query as usize].cell == cell as i32 {
            let query = queries.features[links[index].query as usize];
            let target = targets.features[links[index].target as usize];
            positions[index] = MotionSample { x: query.x, y: query.y, dx: target.x - query.x, dy: target.y - query.y };
            index += 1;
        }
    }

    starts[cell_count] = index as i32;

    // Every cell ranks its own stretch of the links; the stretches are joined in cell order.
    let cells = parallel::map_range(0, cell_count as i32, cancellation_token, |cell| {
        let column = cell % GRID_COLUMNS;
        let left = if column == 0 { 0 } else { 1 };
        let right = if column == GRID_COLUMNS - 1 { 0 } else { 1 };
        let total_neighbor_slots = (left + right) * POINTS_PER_CELL;
        let start = starts[cell as usize];
        let end = starts[cell as usize + 1];
        let mut ranked: Vec<RankedLink> = Vec::with_capacity((end - start).max(0) as usize);
        for i in start..end {
            let sample = positions[i as usize];
            let mut wide = 0;
            let mut narrow = 0;
            let mut nearby = 0;
            let mut weighted = 0;
            for j in starts[(cell - left) as usize]..starts[(cell + right + 1) as usize] {
                let other = positions[j as usize];
                let displacement = square(sample.dx - other.dx) + square(sample.dy - other.dy);
                let ratio = 24.min(links[j as usize].ratio);
                if displacement <= 4 {
                    wide += ratio;
                    let distance = square(sample.x - other.x) + square(sample.y - other.y);
                    weighted += if distance <= 1 { 4 } else { 16 };
                }

                if displacement <= 1 {
                    narrow += ratio;
                    nearby += 1;
                }
            }

            let link = RankedLink {
                r#match: links[i as usize],
                wide_score: normalize(wide >> 4, total_neighbor_slots),
                narrow_score: normalize(narrow >> 4, total_neighbor_slots),
                nearby_count: normalize(nearby, total_neighbor_slots),
                support_score: normalize(weighted >> 4, total_neighbor_slots),
                rank: 0,
            };
            let mut slot = ranked.len();
            ranked.push(link);
            while slot > 0 && ranked[slot - 1].sort_score() < link.sort_score() {
                ranked[slot] = ranked[slot - 1];
                slot -= 1;
            }

            ranked[slot] = link;
        }

        for (rank, link) in ranked.iter_mut().enumerate() {
            link.rank = rank as i32;
        }

        Ok(ranked)
    })?;

    let mut ranked = vec![RankedLink::default(); links.len()];
    for (cell, cell_links) in cells.into_iter().enumerate() {
        let start = starts[cell] as usize;
        ranked[start..start + cell_links.len()].copy_from_slice(&cell_links);
    }

    Ok(ranked)
}

fn normalize(value: i32, neighbor_slots: i32) -> i32 {
    255.min(128 * value / neighbor_slots)
}

fn square(value: i32) -> i32 {
    value * value
}
