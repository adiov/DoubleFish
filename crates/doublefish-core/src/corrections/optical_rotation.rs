//! Port of src/DoubleFish.Core/Corrections/OpticalRotation.cs.

use super::numerics::{Quaternion, Vector3};
use crate::lenses::dotnet_random::DotNetRandom;

/// A scene direction seen in the earlier and in the later frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrackedRay {
    pub(crate) before: Vector3,
    pub(crate) after: Vector3,
}

impl TrackedRay {
    pub(crate) const fn new(before: Vector3, after: Vector3) -> TrackedRay {
        TrackedRay { before, after }
    }
}

const MINIMUM_TRACKS: usize = 8;
const INLIER_DISTANCE_SQUARED: f32 = 0.0000373; // About 0.35 degrees on a unit sphere.
const STATIC_DISTANCE_SQUARED: f32 = 0.0000044; // About 0.12 degrees.

/// Finds the dominant rotation from the later frame's camera rays to the earlier frame's rays.
///
/// Returns the C# result and its `out` rotation, which is the identity for a still camera and is
/// only meaningful when the result is true.
pub(crate) fn try_estimate(rays: &[TrackedRay]) -> (bool, Quaternion) {
    let mut rotation = Quaternion::IDENTITY;
    if rays.len() < MINIMUM_TRACKS + 4 {
        return (false, rotation);
    }

    let mut training: Vec<TrackedRay> = Vec::with_capacity(rays.len());
    let mut validation: Vec<TrackedRay> = Vec::with_capacity(rays.len() / 4);
    for (index, ray) in rays.iter().enumerate() {
        if index % 4 == 0 { &mut validation } else { &mut training }.push(*ray);
    }

    let identity_error = median_distance(&validation, Quaternion::IDENTITY);
    if identity_error <= STATIC_DISTANCE_SQUARED {
        // Leave static views alone. Even clearly tracked foreground motion
        // is irrelevant when most held-out features stay put.
        return (true, rotation);
    }

    let fitted_rays = training;
    let mut random = DotNetRandom::new(0);
    let mut sample = [TrackedRay::new(Vector3::ZERO, Vector3::ZERO); 3];
    let mut best_count = 0_i32;
    let mut best_error = f64::INFINITY;
    for _ in 0..48 {
        for slot in &mut sample {
            *slot = fitted_rays[random.next_below(fitted_rays.len() as i32) as usize];
        }

        let (refined, trial) = try_refine(&sample, Quaternion::IDENTITY, None);
        if !refined {
            continue;
        }

        let mut count = 0_i32;
        let mut error = 0.0_f64;
        for ray in &fitted_rays {
            let distance = Vector3::distance_squared(Vector3::transform(ray.after, trial), ray.before);
            if distance < INLIER_DISTANCE_SQUARED {
                count += 1;
                error += f64::from(distance);
            }
        }

        if count > best_count || (count == best_count && error < best_error) {
            rotation = trial;
            best_count = count;
            best_error = error;
        }
    }

    if (best_count as usize) < MINIMUM_TRACKS || f64::from(best_count) < fitted_rays.len() as f64 * 0.6 {
        return (false, rotation);
    }

    for _ in 0..3 {
        let (refined, improved) = try_refine(&fitted_rays, rotation, Some(INLIER_DISTANCE_SQUARED));
        if !refined {
            return (false, rotation);
        }

        rotation = improved;
    }

    let validation_error = median_distance(&validation, rotation);
    (validation_error < min(INLIER_DISTANCE_SQUARED, identity_error * 0.60_f32), rotation)
}

/// `Math.Min(float, float)`.
fn min(first: f32, second: f32) -> f32 {
    if first != second {
        if !first.is_nan() {
            return if first < second { first } else { second };
        }

        return first;
    }

    if first.is_sign_negative() { first } else { second }
}

fn median_distance(rays: &[TrackedRay], rotation: Quaternion) -> f32 {
    let mut distances: Vec<f32> =
        rays.iter().map(|ray| Vector3::distance_squared(Vector3::transform(ray.after, rotation), ray.before)).collect();
    // `Array.Sort(float[])`: ascending, with every not-a-number first.
    let mut not_numbers = 0;
    for index in 0..distances.len() {
        if distances[index].is_nan() {
            distances.swap(index, not_numbers);
            not_numbers += 1;
        }
    }

    distances[not_numbers..].sort_unstable_by(|first, second| first.partial_cmp(second).expect("numbers"));
    (distances[(distances.len() - 1) / 2] + distances[distances.len() / 2]) * 0.5
}

/// Returns the C# result and its `out` rotation (`improved`).
fn try_refine(rays: &[TrackedRay], rotation: Quaternion, inlier_tolerance: Option<f32>) -> (bool, Quaternion) {
    let (mut a, mut b, mut c, mut d, mut e, mut f) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut rhs = Vector3::ZERO;
    for ray in rays {
        let current = Vector3::transform(ray.after, rotation);
        let difference = ray.before - current;
        if let Some(tolerance) = inlier_tolerance {
            if difference.length_squared() > tolerance {
                continue;
            }
        }

        // For a small correction w, the tracked direction changes by w x current.
        // The normal matrix of this least-squares problem is I - current * current^T.
        // The products and the differences from 1 are single precision, the sums double.
        a += f64::from(1.0_f32 - current.x * current.x);
        b -= f64::from(current.x * current.y);
        c -= f64::from(current.x * current.z);
        d += f64::from(1.0_f32 - current.y * current.y);
        e -= f64::from(current.y * current.z);
        f += f64::from(1.0_f32 - current.z * current.z);
        rhs += Vector3::cross(current, difference);
    }

    let aa = d * f - e * e;
    let ab = c * e - b * f;
    let ac = b * e - c * d;
    let ad = a * f - c * c;
    let ae = b * c - a * e;
    let af = a * d - b * b;
    let determinant = a * aa + b * ab + c * ac;
    if determinant <= 1e-5 {
        return (false, rotation);
    }

    let (rhs_x, rhs_y, rhs_z) = (f64::from(rhs.x), f64::from(rhs.y), f64::from(rhs.z));
    let delta = Vector3::new(
        ((aa * rhs_x + ab * rhs_y + ac * rhs_z) / determinant) as f32,
        ((ab * rhs_x + ad * rhs_y + ae * rhs_z) / determinant) as f32,
        ((ac * rhs_x + ae * rhs_y + af * rhs_z) / determinant) as f32,
    );
    let angle = delta.length();
    if angle > 0.35_f32 {
        return (false, rotation);
    }

    let improved = if angle > 1e-6_f32 {
        Quaternion::normalize(Quaternion::create_from_axis_angle(delta / angle, angle) * rotation)
    } else {
        rotation
    };
    (true, improved)
}
