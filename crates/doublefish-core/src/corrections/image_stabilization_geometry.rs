//! Port of src/DoubleFish.Core/Corrections/ImageStabilizationGeometry.cs and
//! src/DoubleFish.Core/Corrections/ImageStabilizationGeometry.Matches.cs (one C# partial class).
//!
//! The calibrated R5 C rays and epipolar coordinates used in stabilization analysis.

use std::cmp::Ordering;
use std::sync::Arc;

use super::image_motion_fit::Match;
use super::stabilization_features::{self, Eye, Stereo};
use super::stabilization_matcher::{self, Projection};
use super::stabilization_ranking::{self, RankedLink};
use super::{stabilization_math, throw_if_cancellation_requested, Result};
use crate::api::{DistortionCoefficients, FactoryEyeModel, FactoryLensModel, ViewerEye};
use crate::calibration::factory_eye_rotation;
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::ViewDirection;
use crate::support::cmath;
use crate::CancellationToken;

const RADIUS_STEPS: i32 = 4096;
const MAXIMUM_TABLE_RADIUS: f64 = 1.12;
const MINIMUM_NORMAL: f64 = 2.2250738585072014e-308;

#[derive(Clone, Copy, Debug)]
struct Calibration {
    eye: FactoryEyeModel,
    inverse: RotationMatrix,
    shear_x: f64,
    shear_y: f64,
}

impl Calibration {
    fn r#for(eye: &FactoryEyeModel, offsets: (i32, i32)) -> Calibration {
        Calibration {
            eye: *eye,
            inverse: factory_eye_rotation::to_matrix(eye).inverse(),
            shear_x: f64::from(offsets.0) * 2e-9,
            shear_y: f64::from(offsets.1) * 2e-9,
        }
    }
}

/// Camera-space forward points along negative Z.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Ray {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) z: f64,
}

impl Ray {
    pub(crate) const fn new(x: f64, y: f64, z: f64) -> Ray {
        Ray { x, y, z }
    }

    pub(crate) fn length(&self) -> f64 {
        (self.y * self.y + self.x * self.x + self.z * self.z).sqrt()
    }
}

/// The calibrated R5 C rays and epipolar coordinates used in stabilization analysis.
#[derive(Clone, Debug)]
pub(crate) struct ImageStabilizationGeometry {
    model: FactoryLensModel,
    inverse_radius: Vec<f64>,
    left: Calibration,
    right: Calibration,
}

impl ImageStabilizationGeometry {
    pub(crate) fn new(model: &FactoryLensModel) -> ImageStabilizationGeometry {
        ImageStabilizationGeometry {
            model: model.clone(),
            inverse_radius: create_inverse_radius(&model.distortion_percent_coefficients),
            left: Calibration::r#for(&model.left_eye, model.left_calibration_shift_nanometres),
            right: Calibration::r#for(&model.right_eye, model.right_calibration_shift_nanometres),
        }
    }

    /// (LeftHalf, RightHalf)
    pub(crate) fn project(
        &self,
        stereo: &Stereo,
        cancellation_token: &CancellationToken,
    ) -> Result<(Vec<Projection>, Vec<Projection>)> {
        Ok((
            self.project_eye(&stereo.sensor_left, false, cancellation_token)?,
            self.project_eye(&stereo.sensor_right, true, cancellation_token)?,
        ))
    }

    fn project_eye(&self, eye: &Eye, right_half: bool, cancellation_token: &CancellationToken) -> Result<Vec<Projection>> {
        let mut result = vec![Projection::default(); eye.features.len()];
        let scale = self.model.frame_height_pixels / eye.height;
        let origin = if right_half { self.model.frame_width_pixels / 2 } else { 0 };
        let lens = if right_half { self.model.eye_in_right_half_of_frame() } else { self.model.eye_in_left_half_of_frame() };
        for (i, projection) in result.iter_mut().enumerate() {
            throw_if_cancellation_requested(cancellation_token)?;
            let feature = eye.features[i];
            let Some(ray) = self.try_ray(lens, f64::from(feature.x * scale + origin), f64::from(feature.y * scale)) else {
                *projection = Projection { epipolar: 0.0, angle: f64::MAX };
                continue;
            };

            let inverse_length = 1.0 / ray.length();
            let azimuth = stabilization_math::atan2(ray.x * inverse_length, ray.z * inverse_length);
            let polar = stabilization_math::asin(ray.y * inverse_length);
            let epipolar = if right_half { cmath::tan(polar) / cmath::cos(azimuth) } else { polar };
            *projection = Projection { epipolar, angle: azimuth };
        }

        Ok(result)
    }

    fn try_ray(&self, lens: ViewerEye, input_x: f64, input_y: f64) -> Option<Ray> {
        let calibration = if lens == ViewerEye::Left { &self.left } else { &self.right };
        let eye = &calibration.eye;
        let inverse_scale = 1.0 / eye.radius_90_pixels;
        let mut x = ((input_x - eye.center_x_pixels) * inverse_scale) / eye.magnify_horizontal;
        let mut y = (-(input_y - eye.center_y_pixels) * inverse_scale) / eye.magnify_vertical;
        let radius = (y * y + x * x).sqrt();
        let sample = radius * f64::from(RADIUS_STEPS);
        let index = (self.inverse_radius.len() as i32 - 2).min(sample as i32);
        let weight = f64::from(index + 1) - sample;
        let undistorted = ((1.0 - weight) * self.inverse_radius[(index + 1) as usize]
            + weight * self.inverse_radius[index as usize])
            / (radius + MINIMUM_NORMAL);
        x *= undistorted;
        y *= undistorted;
        let angle = (y * y + x * x).sqrt();
        // As the C# `!(angle <= ...)`: an angle that is not a number is outside the lens.
        let inside = angle <= self.model.fov_degrees * (1.0 / 180.0);
        if !inside {
            return None;
        }

        let mut phi = stabilization_math::acos(x / (angle + MINIMUM_NORMAL));
        if y < 0.0 {
            phi = -phi;
        }

        let theta = angle * (std::f64::consts::PI / 2.0);
        let (sin_theta, cos_theta) = stabilization_math::sin_cos(theta);
        let (sin_phi, cos_phi) = stabilization_math::sin_cos(phi);
        let z = -cos_theta;
        let rx = cos_phi * sin_theta - z * calibration.shear_x;
        let ry = sin_phi * sin_theta - z * calibration.shear_y;
        let direction = calibration.inverse.apply(ViewDirection::new(rx, ry, -z));
        Some(Ray::new(direction.right, direction.up, -direction.forward))
    }
}

pub(crate) fn create_inverse_radius(coefficients: &DistortionCoefficients) -> Vec<f64> {
    const INITIAL_STEP: f64 = 0.010000000000000002;
    const RADIUS_TOLERANCE: f64 = 1e-14;
    // `Math.Round(value, 6)`: scaled by a power of ten, rounded half to even and scaled back.
    let distortion: Vec<f64> = coefficients
        .as_slice()
        .iter()
        .map(|&value| if value.abs() < 1e16 { (value * 1e6).round_ties_even() / 1e6 } else { value })
        .collect();
    let mut samples = vec![0.0_f64; (f64::from(RADIUS_STEPS) * MAXIMUM_TABLE_RADIUS).ceil() as usize + 1];
    for (i, sample) in samples.iter_mut().enumerate() {
        let wanted = i as f64 / f64::from(RADIUS_STEPS);
        let mut step = (INITIAL_STEP / f64::from(RADIUS_STEPS)).max(wanted * INITIAL_STEP);
        let mut angle = wanted;
        let mut previous = -1e300;
        let mut falling = false;
        for _ in 0..10_000 {
            let squared = angle * angle;
            let cubed = squared * angle;
            let fourth = cubed * angle;
            let fifth = fourth * angle;
            let sixth = fifth * angle;
            let low = (distortion[0] * angle + distortion[1] * squared) + distortion[2] * cubed;
            let high = distortion[5] * sixth + (distortion[4] * fifth + distortion[3] * fourth);
            let mapped = ((high + low) * 0.01 + 1.0) * angle;
            if mapped == previous || (mapped - RADIUS_TOLERANCE <= wanted && wanted <= mapped + RADIUS_TOLERANCE) {
                break;
            }

            previous = mapped;
            let next_falling = wanted <= mapped;
            if next_falling != falling {
                step *= 0.1;
            }

            falling = next_falling;
            let next = if falling { angle - step } else { angle + step };
            if angle == next {
                break;
            }

            angle = next;
        }

        *sample = angle;
    }

    samples
}

// ---- ImageStabilizationGeometry.Matches.cs ----

const TEMPORAL_BUCKETS: usize = 16;
const MINIMUM_MATCHES: usize = 100;
const MAXIMUM_MATCHES: i32 = 2800;
const MAXIMUM_WEIGHTED_DISTANCE: f64 = 70.0;
const DISPLACEMENT_SCALE: f64 = 0.4052847345693511;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StereoPointPair {
    pub(crate) reference: Ray,
    pub(crate) current: Ray,
}

/// The features of the sensor's left image and the triangulated point of each, if any. The C#
/// record struct holds two array references; here they are shared through `Arc`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrackingFrame {
    pub(crate) features: Eye,
    pub(crate) depths: Arc<[Option<Ray>]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct MotionInput {
    pub(crate) matches: Vec<Match>,
    pub(crate) relative_count: i32,
}

impl MotionInput {
    pub(crate) fn is_sufficient(&self) -> bool {
        self.matches.len() >= MINIMUM_MATCHES
    }
}

impl ImageStabilizationGeometry {
    pub(crate) fn extract_frame(&self, luma: &[f32], cancellation_token: &CancellationToken) -> Result<TrackingFrame> {
        let stereo = stabilization_features::extract(
            luma,
            self.model.frame_width_pixels,
            self.model.frame_height_pixels,
            cancellation_token,
        )?;
        let (left, right) = self.project(&stereo, cancellation_token)?;
        let matches =
            stabilization_matcher::match_stereo(&stereo.sensor_left, &stereo.sensor_right, &left, &right, cancellation_token)?;
        let ranked = stabilization_ranking::rank(&stereo.sensor_left, &stereo.sensor_right, &matches, cancellation_token)?;
        let depths = self.triangulate(&stereo, &ranked, cancellation_token)?;
        Ok(TrackingFrame { features: stereo.sensor_left, depths: depths.into() })
    }

    /// (Input, Temporal, Depths)
    pub(crate) fn match_frames(
        &self,
        before: &TrackingFrame,
        current: &TrackingFrame,
        maximum_displacement: f64,
        cancellation_token: &CancellationToken,
    ) -> Result<(MotionInput, i32, Vec<StereoPointPair>)> {
        let scale = self.model.frame_height_pixels / current.features.height;
        let temporal = stabilization_matcher::match_temporal(&before.features, &current.features, cancellation_token)?;
        let ranked = stabilization_ranking::rank(&before.features, &current.features, &temporal, cancellation_token)?;
        let points = join_temporal(
            &before.features,
            &current.features,
            &before.depths,
            &current.depths,
            &ranked,
            scale,
            maximum_displacement,
            cancellation_token,
        )?;
        Ok((prepare_motion(&points, cancellation_token)?, temporal.len() as i32, points))
    }

    pub(crate) fn triangulate(
        &self,
        stereo: &Stereo,
        matches: &[RankedLink],
        cancellation_token: &CancellationToken,
    ) -> Result<Vec<Option<Ray>>> {
        let mut result: Vec<Option<Ray>> = vec![None; stereo.sensor_left.features.len()];
        let scale = self.model.frame_height_pixels / stereo.sensor_left.height;
        let center_offset = f64::from(scale - 1) * 0.5;
        let right_origin = self.model.frame_width_pixels / 2;
        let half_baseline = self.model.baseline_millimetres * 0.0005;
        for r#match in matches {
            throw_if_cancellation_requested(cancellation_token)?;
            let query = stereo.sensor_left.features[r#match.r#match.query as usize];
            let target = stereo.sensor_right.features[r#match.r#match.target as usize];
            let Some(from_right_half) = self.try_ray(
                self.model.eye_in_right_half_of_frame(),
                f64::from(target.x * scale) + center_offset + f64::from(right_origin),
                f64::from(target.y * scale) + center_offset,
            ) else {
                continue;
            };
            let Some(from_left_half) = self.try_ray(
                self.model.eye_in_left_half_of_frame(),
                f64::from(query.x * scale) + center_offset,
                f64::from(query.y * scale) + center_offset,
            ) else {
                continue;
            };
            if let Some(point) = try_intersect(from_right_half, from_left_half, half_baseline) {
                result[r#match.r#match.query as usize] = Some(point);
            }
        }

        Ok(result)
    }
}

pub(crate) fn displacement_limit(angle: f64, half_width: i32) -> f64 {
    let pan_and_tilt = angle + angle;
    pan_and_tilt * f64::from(half_width) * f64::from(half_width) * pan_and_tilt * DISPLACEMENT_SCALE
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn join_temporal(
    reference: &Eye,
    current: &Eye,
    reference_points: &[Option<Ray>],
    current_points: &[Option<Ray>],
    matches: &[RankedLink],
    scale: i32,
    maximum_displacement_squared: f64,
    cancellation_token: &CancellationToken,
) -> Result<Vec<StereoPointPair>> {
    let mut buckets: Vec<Vec<StereoPointPair>> = vec![Vec::new(); TEMPORAL_BUCKETS];
    let scale_f = scale as f32;
    let center_offset = (scale - 1) as f32 * 0.5_f32;
    let bucket_width = (current.width as f32 * scale_f) / TEMPORAL_BUCKETS as f32;
    for r#match in matches {
        throw_if_cancellation_requested(cancellation_token)?;
        let (Some(a), Some(b)) =
            (reference_points[r#match.r#match.query as usize], current_points[r#match.r#match.target as usize])
        else {
            continue;
        };

        let query = reference.features[r#match.r#match.query as usize];
        let target = current.features[r#match.r#match.target as usize];
        let x = target.x as f32 * scale_f + center_offset;
        let y = target.y as f32 * scale_f + center_offset;
        let dx = x - (query.x as f32 * scale_f + center_offset);
        let dy = y - (query.y as f32 * scale_f + center_offset);
        if f64::from(dx * dx + dy * dy) <= maximum_displacement_squared {
            let mut bucket = TEMPORAL_BUCKETS - 1;
            while bucket > 0 && bucket as f32 * bucket_width > x {
                bucket -= 1;
            }

            buckets[bucket].push(StereoPointPair { reference: a, current: b });
        }
    }

    Ok(buckets.into_iter().flatten().collect())
}

/// `Comparer<double>.Default`: a not-a-number is smaller than every number and equal to itself.
fn compare_doubles(first: f64, second: f64) -> Ordering {
    first.partial_cmp(&second).unwrap_or_else(|| second.is_nan().cmp(&first.is_nan()))
}

pub(crate) fn prepare_motion(pairs: &[StereoPointPair], cancellation_token: &CancellationToken) -> Result<MotionInput> {
    let mut matches: Vec<Match> = Vec::with_capacity(pairs.len());
    for pair in pairs {
        throw_if_cancellation_requested(cancellation_token)?;
        let a = pair.reference;
        let b = pair.current;
        let length = (a.x * a.x + a.y * a.y + a.z * a.z).sqrt();
        if -a.z / length <= 0.0 {
            let weight = 1.0 / crate::support::dotnet_math::min(length, MAXIMUM_WEIGHTED_DISTANCE);
            let azimuth = stabilization_math::atan2(a.y / length, a.x / length);
            matches.push(Match::new(a.x, a.y, -a.z, b.x, b.y, -b.z, weight, azimuth));
        }
    }

    let relative_count = matches.len() as i32;
    if matches.len() < MINIMUM_MATCHES {
        return Ok(MotionInput { matches, relative_count });
    }

    // `OrderBy` is a stable sort.
    let mut sorted = matches;
    sorted.sort_by(|first, second| compare_doubles(first.confidence, second.confidence));
    let far_count = (MAXIMUM_MATCHES / 2).min(relative_count / 4);
    let cutoff = sorted[far_count as usize].confidence;
    let stride = (relative_count - far_count) / (MAXIMUM_MATCHES - far_count);
    let mut retained: Vec<Match> = Vec::with_capacity(relative_count.min(MAXIMUM_MATCHES) as usize);
    let mut i = 0_i32;
    while (i as usize) < sorted.len() && (retained.len() as i32) < MAXIMUM_MATCHES {
        if sorted[i as usize].confidence <= cutoff || stride == 0 || i % stride == 0 {
            retained.push(sorted[i as usize]);
        }

        i += 1;
    }

    Ok(MotionInput { matches: retained, relative_count })
}

fn try_intersect(left_eye: Ray, right_eye: Ray, half_baseline: f64) -> Option<Ray> {
    let cross_product = cross(left_eye, right_eye);
    let determinant =
        cross_product.y * cross_product.y + cross_product.x * cross_product.x + cross_product.z * cross_product.z;
    if determinant == 0.0 {
        return None;
    }

    let separation = Ray::new(half_baseline - -half_baseline, 0.0, 0.0);
    let inverse = 1.0 / determinant;
    let depth_left = dot(cross(separation, right_eye), cross_product) * inverse;
    let depth_right = dot(cross(separation, left_eye), cross_product) * inverse;
    Some(Ray::new(
        ((left_eye.x * depth_left - half_baseline) + (right_eye.x * depth_right + half_baseline)) * 0.5,
        ((left_eye.y * depth_left + 0.0) + (right_eye.y * depth_right + 0.0)) * 0.5,
        ((right_eye.z * depth_right + 0.0) + (left_eye.z * depth_left + 0.0)) * 0.5,
    ))
}

fn cross(a: Ray, b: Ray) -> Ray {
    Ray::new(b.z * a.y - b.y * a.z, b.x * a.z - a.x * b.z, a.x * b.y - b.x * a.y)
}

fn dot(a: Ray, b: Ray) -> f64 {
    a.y * b.y + a.x * b.x + a.z * b.z
}
