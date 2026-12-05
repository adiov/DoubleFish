//! Port of src/DoubleFish.Core/Lenses/CircleFit.cs.
//!
//! Plain circle arithmetic: the circle through three points, and the circle that fits many
//! points best.

use crate::api::EyeCircle;
use crate::support::cmath;

/// A point believed to lie on the rim of an image circle, in pixel coordinates of the analysed
/// picture (origin top-left, y down, a pixel's centre at +0.5).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EdgePoint {
    /// Horizontal position in pixels.
    pub(crate) x: f64,
    /// Vertical position in pixels.
    pub(crate) y: f64,
}

impl EdgePoint {
    pub(crate) const fn new(x: f64, y: f64) -> EdgePoint {
        EdgePoint { x, y }
    }
}

/// The circle passing exactly through three points (their circumcircle), or `None` when the
/// points lie (almost) on one line and no such circle exists.
pub(crate) fn through_three_points(a: EdgePoint, b: EdgePoint, c: EdgePoint) -> Option<EyeCircle> {
    // Standard circumcentre formula, with the first point moved to the
    // origin to keep the numbers small.
    let bx = b.x - a.x;
    let by = b.y - a.y;
    let cx = c.x - a.x;
    let cy = c.y - a.y;

    let twice_cross_product = 2.0 * ((bx * cy) - (by * cx));
    const NEARLY_ON_ONE_LINE: f64 = 1e-9;
    if twice_cross_product.abs() < NEARLY_ON_ONE_LINE {
        return None;
    }

    let b_length_squared = (bx * bx) + (by * by);
    let c_length_squared = (cx * cx) + (cy * cy);
    let center_x = ((cy * b_length_squared) - (by * c_length_squared)) / twice_cross_product;
    let center_y = ((bx * c_length_squared) - (cx * b_length_squared)) / twice_cross_product;
    let radius = ((center_x * center_x) + (center_y * center_y)).sqrt();

    Some(EyeCircle::new(center_x + a.x, center_y + a.y, radius))
}

/// The least-squares circle through many points (the algebraic fit often called the Kasa fit),
/// or `None` when the points do not determine a circle.
///
/// A circle satisfies x^2 + y^2 = 2a*x + 2b*y + c, with centre (a, b) and radius
/// sqrt(c + a^2 + b^2). That is linear in a, b and c, so the best values come from one small
/// system of linear equations. The fit is accurate when the points are close to a circle, which
/// is why outliers are removed first (see `robust_circle_fitter`).
pub(crate) fn least_squares(points: &[EdgePoint]) -> Option<EyeCircle> {
    if points.len() < 3 {
        return None;
    }

    // Work relative to the average point: it keeps the sums small and
    // the equations well behaved.
    let mean_x = average(points, |point| point.x);
    let mean_y = average(points, |point| point.y);

    let (mut sum_xx, mut sum_xy, mut sum_yy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut sum_xz, mut sum_yz, mut sum_z) = (0.0_f64, 0.0_f64, 0.0_f64);
    for point in points {
        let x = point.x - mean_x;
        let y = point.y - mean_y;
        let z = (x * x) + (y * y);
        sum_xx += x * x;
        sum_xy += x * y;
        sum_yy += y * y;
        sum_xz += x * z;
        sum_yz += y * z;
        sum_z += z;
    }

    // Because the coordinates are centred, sum(x) = sum(y) = 0 and the
    // three equations reduce to two for the centre:
    //   2a*sumXX + 2b*sumXY = sumXZ
    //   2a*sumXY + 2b*sumYY = sumYZ
    // and c = sumZ / n.
    let determinant = (sum_xx * sum_yy) - (sum_xy * sum_xy);
    let scale = sum_xx + sum_yy;
    const RELATIVE_TOLERANCE: f64 = 1e-12;
    if scale <= 0.0 || determinant.abs() < RELATIVE_TOLERANCE * scale * scale {
        return None;
    }

    let a = ((sum_xz * sum_yy) - (sum_yz * sum_xy)) / (2.0 * determinant);
    let b = ((sum_yz * sum_xx) - (sum_xz * sum_xy)) / (2.0 * determinant);
    let c = sum_z / points.len() as f64;
    let radius = (c + (a * a) + (b * b)).sqrt();

    Some(EyeCircle::new(a + mean_x, b + mean_y, radius))
}

/// Improves a circle so that it minimises the sum of squared **distances from the rim** (the
/// "geometric" fit), starting from a circle that is already close.
///
/// [`least_squares`] is fast and needs no starting value, but it minimises a slightly different
/// quantity and is known to come out too small when the points cover only part of the circle and
/// are noisy (pixel positions are whole numbers, so they always are). An image circle cut off by
/// the frame edge or half hidden in a dark scene is exactly that case.
///
/// Method: for a given centre the best radius is simply the mean distance of the points from it.
/// That leaves the centre (two unknowns), which is improved by Gauss-Newton steps: linearise how
/// each point's distance changes when the centre moves, solve the resulting 2 x 2 system, repeat
/// until the centre stops moving.
///
/// `points` are points on the rim (outliers already removed); `start` is a circle close to the
/// answer, for example from [`least_squares`]. Returns the refined circle, or `start` itself
/// when the points do not allow a refinement.
pub(crate) fn refine_geometric(points: &[EdgePoint], start: EyeCircle) -> EyeCircle {
    if points.len() < 3 {
        return start;
    }

    const MAX_STEPS: i32 = 20;
    const STOP_WHEN_STEP_BELOW_PIXELS: f64 = 1e-6;
    let mut center_x = start.center_x_pixels;
    let mut center_y = start.center_y_pixels;
    let count = points.len() as f64;

    for _ in 0..MAX_STEPS {
        // Unit vectors from the centre to each point, and the distances.
        let (mut sum_distance, mut sum_unit_x, mut sum_unit_y) = (0.0_f64, 0.0_f64, 0.0_f64);
        for point in points {
            let dx = point.x - center_x;
            let dy = point.y - center_y;
            let distance = ((dx * dx) + (dy * dy)).sqrt();
            if distance <= 0.0 {
                return start;
            }

            sum_distance += distance;
            sum_unit_x += dx / distance;
            sum_unit_y += dy / distance;
        }

        let mean_distance = sum_distance / count;
        let mean_unit_x = sum_unit_x / count;
        let mean_unit_y = sum_unit_y / count;

        // Residual of a point: distance - meanDistance. Moving the centre
        // by (sx, sy) changes it by -((unitX - meanUnitX)*sx + (unitY - meanUnitY)*sy).
        let (mut sum_jx_jx, mut sum_jx_jy, mut sum_jy_jy) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut sum_jx_residual, mut sum_jy_residual) = (0.0_f64, 0.0_f64);
        for point in points {
            let dx = point.x - center_x;
            let dy = point.y - center_y;
            let distance = ((dx * dx) + (dy * dy)).sqrt();
            let jx = (dx / distance) - mean_unit_x;
            let jy = (dy / distance) - mean_unit_y;
            let residual = distance - mean_distance;
            sum_jx_jx += jx * jx;
            sum_jx_jy += jx * jy;
            sum_jy_jy += jy * jy;
            sum_jx_residual += jx * residual;
            sum_jy_residual += jy * residual;
        }

        let determinant = (sum_jx_jx * sum_jy_jy) - (sum_jx_jy * sum_jx_jy);
        if determinant.abs() < 1e-12 {
            return start;
        }

        let step_x = ((sum_jx_residual * sum_jy_jy) - (sum_jy_residual * sum_jx_jy)) / determinant;
        let step_y = ((sum_jy_residual * sum_jx_jx) - (sum_jx_residual * sum_jx_jy)) / determinant;
        center_x += step_x;
        center_y += step_y;

        if step_x.abs() < STOP_WHEN_STEP_BELOW_PIXELS && step_y.abs() < STOP_WHEN_STEP_BELOW_PIXELS {
            break;
        }
    }

    let radius = average(points, |point| (cmath::pow(point.x - center_x, 2.0) + cmath::pow(point.y - center_y, 2.0)).sqrt());
    let refined_is_sane = center_x.is_finite() && center_y.is_finite() && radius.is_finite() && radius > 0.0;
    if refined_is_sane { EyeCircle::new(center_x, center_y, radius) } else { start }
}

/// How far a point is from the circle's rim, in pixels. Positive = outside the circle,
/// negative = inside.
pub(crate) fn signed_distance_from_rim(circle: &EyeCircle, point: EdgePoint) -> f64 {
    let dx = point.x - circle.center_x_pixels;
    let dy = point.y - circle.center_y_pixels;
    ((dx * dx) + (dy * dy)).sqrt() - circle.radius_pixels
}

/// LINQ's `points.Average(selector)`: the values added up in order, divided by their number.
fn average(points: &[EdgePoint], selector: impl Fn(&EdgePoint) -> f64) -> f64 {
    let mut sum = 0.0_f64;
    for point in points {
        sum += selector(point);
    }

    sum / points.len() as f64
}
