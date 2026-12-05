//! Port of src/DoubleFish.Core/Lenses/RobustCircleFitter.cs.
//!
//! Fits a circle to edge points of which many may be wrong.
//!
//! **Why plain least squares is not enough.** The edge points are the outermost lit pixels of
//! each row and column. Where the scene is dark near the rim (night sky, a black wall) the
//! outermost lit pixel is somewhere inside the circle, not on its rim. Such points can be a large
//! share of all points and they all err in the same direction, so averaging them in would shrink
//! and shift the circle.
//!
//! **Method** (the classic "RANSAC" scheme): repeatedly pick three points, draw the circle
//! through them, and count how many of all points lie on that circle's rim. True rim points agree
//! with each other, wrong points do not, so the circle with the most supporters is the rim. Its
//! supporters are then fitted by least squares (see [`circle_fit::refine_geometric`]) to average
//! out pixel noise. The random picks use a fixed seed, so the same picture always gives the same
//! answer.

use super::circle_fit::{self, EdgePoint};
use super::dotnet_random::DotNetRandom;
use crate::api::EyeCircle;
use crate::support::cmath;

/// Result of [`fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RobustCircleFitResult {
    /// The fitted circle.
    pub(crate) circle: EyeCircle,

    /// How many of the candidate points lie on its rim (within the tolerance).
    pub(crate) inlier_count: i32,

    /// Share of the circumference, 0 to 1, along which those points are found. A real image
    /// circle is supported all around (or along long arcs); a chance alignment, such as a circle
    /// grazing the straight sides of a rectangle, is supported only in a few short stretches.
    pub(crate) arc_coverage: f64,
}

/// Number of three-point trials. With 500 trials the rim is found even when only a quarter of the points lie on it.
const TRIAL_COUNT: i32 = 500;

/// Fixed seed for the random picks: detection must be repeatable.
const RANDOM_SEED: i32 = 180;

/// How many times the supporters are re-selected and re-fitted after the best trial.
const REFINEMENT_ROUNDS: i32 = 4;

/// Finds the circle supported by the most points.
///
/// `points` are the candidate rim points; a point supports a circle when it is at most
/// `tolerance_pixels` from its rim; circles outside `min_radius_pixels..=max_radius_pixels` are
/// not considered. Returns the best circle and its number of supporters, or `None` when no trial
/// produced a circle in the allowed size range.
pub(crate) fn fit(
    points: &[EdgePoint],
    tolerance_pixels: f64,
    min_radius_pixels: f64,
    max_radius_pixels: f64,
) -> Option<RobustCircleFitResult> {
    if points.len() < 3 {
        return None;
    }

    let mut random = DotNetRandom::new(RANDOM_SEED);
    let point_count = points.len() as i32;
    let mut best_circle: Option<EyeCircle> = None;
    let mut best_inlier_count = 0;

    for _ in 0..TRIAL_COUNT {
        let a = points[random.next_below(point_count) as usize];
        let b = points[random.next_below(point_count) as usize];
        let c = points[random.next_below(point_count) as usize];

        let Some(candidate) = circle_fit::through_three_points(a, b, c) else {
            continue;
        };
        if candidate.radius_pixels < min_radius_pixels || candidate.radius_pixels > max_radius_pixels {
            continue;
        }

        let inlier_count = count_inliers(points, &candidate, tolerance_pixels);
        if inlier_count > best_inlier_count {
            best_inlier_count = inlier_count;
            best_circle = Some(candidate);
        }
    }

    let mut best_circle = best_circle?;

    // The best trial passes through just three (noisy) points. Fit all of
    // its supporters instead, then look for supporters of the improved
    // circle, and so on; this settles within a few rounds.
    for _ in 0..REFINEMENT_ROUNDS {
        let inliers = select_inliers(points, &best_circle, tolerance_pixels);
        let Some(algebraic_fit) = circle_fit::least_squares(&inliers) else {
            break;
        };

        let refined = circle_fit::refine_geometric(&inliers, algebraic_fit);
        if refined.radius_pixels < min_radius_pixels || refined.radius_pixels > max_radius_pixels {
            break;
        }

        // The fitted circle is kept even if it has a few supporters fewer
        // than the three-point circle: it is centred on the rim points
        // instead of passing through three arbitrary ones.
        best_circle = refined;
        best_inlier_count = count_inliers(points, &refined, tolerance_pixels);
    }

    let arc_coverage = measure_arc_coverage(&select_inliers(points, &best_circle, tolerance_pixels), &best_circle);
    Some(RobustCircleFitResult { circle: best_circle, inlier_count: best_inlier_count, arc_coverage })
}

/// Share of the circle's circumference, from 0 to 1, that has supporting points on it. The
/// circle is divided into 36 sectors of 10 degrees as seen from its centre, and the sectors
/// containing at least one point are counted.
fn measure_arc_coverage(inliers: &[EdgePoint], circle: &EyeCircle) -> f64 {
    const SECTOR_COUNT: i32 = 36;
    let mut sector_has_point = [false; SECTOR_COUNT as usize];
    for point in inliers {
        let angle = cmath::atan2(point.y - circle.center_y_pixels, point.x - circle.center_x_pixels); // -pi..pi
        let turn_fraction = (angle + std::f64::consts::PI) / (2.0 * std::f64::consts::PI); // 0..1
        let sector = (SECTOR_COUNT - 1).min((turn_fraction * f64::from(SECTOR_COUNT)) as i32);
        sector_has_point[sector as usize] = true;
    }

    sector_has_point.iter().filter(|has_point| **has_point).count() as f64 / f64::from(SECTOR_COUNT)
}

fn count_inliers(points: &[EdgePoint], circle: &EyeCircle, tolerance_pixels: f64) -> i32 {
    let mut count = 0;
    for point in points {
        if circle_fit::signed_distance_from_rim(circle, *point).abs() <= tolerance_pixels {
            count += 1;
        }
    }

    count
}

fn select_inliers(points: &[EdgePoint], circle: &EyeCircle, tolerance_pixels: f64) -> Vec<EdgePoint> {
    let mut inliers = Vec::new();
    for point in points {
        if circle_fit::signed_distance_from_rim(circle, *point).abs() <= tolerance_pixels {
            inliers.push(*point);
        }
    }

    inliers
}
