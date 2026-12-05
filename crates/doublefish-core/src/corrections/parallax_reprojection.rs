//! Port of src/DoubleFish.Core/Corrections/ParallaxReprojection.cs.
//!
//! Triangulates one feature pair and measures symmetric reprojection error on the sensor.

use crate::api::{FactoryEyeModel, FactoryLensModel, SourcePixel, ViewerEye};
use crate::calibration::factory_eye_rotation;
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::cmath;

/// One feature seen by both eyes, in source pixels, and its rank inside its grid cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ParallaxPair {
    pub(crate) left: SourcePixel,
    pub(crate) right: SourcePixel,
    pub(crate) rank: i32,
}

impl ParallaxPair {
    pub(crate) const fn new(left: SourcePixel, right: SourcePixel, rank: i32) -> ParallaxPair {
        ParallaxPair { left, right, rank }
    }
}

/// A pair with the rig direction of its left point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PreparedPair {
    pub(crate) pair: ParallaxPair,
    pub(crate) left_ray: ViewDirection,
}

/// A candidate change of the right eye: the shift of its centre and its rotation both ways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EyeAdjustment {
    pub(crate) shift_x: f64,
    pub(crate) shift_y: f64,
    pub(crate) right_rotation: RotationMatrix,
    pub(crate) right_inverse: RotationMatrix,
}

impl EyeAdjustment {
    pub(crate) const fn new(
        shift_x: f64,
        shift_y: f64,
        right_rotation: RotationMatrix,
        right_inverse: RotationMatrix,
    ) -> EyeAdjustment {
        EyeAdjustment { shift_x, shift_y, right_rotation, right_inverse }
    }
}

const INVERSE_RADIUS_SAMPLES: i32 = 8192;
const MINIMUM_DEPTH: f64 = -1000.0 + 0.0001;
const MAXIMUM_DEPTH: f64 = 1000.0 - 0.0001;

pub(crate) struct ParallaxReprojection {
    factory: FactoryLensModel,
    left_rotation: RotationMatrix,
    left_eye: FactoryEyeModel,
    right_eye: FactoryEyeModel,
    left_shear: (f64, f64),
    right_shear: (f64, f64),
    baseline: f64,
    field_limit: f64,
    maximum_radius: f64,
    inverse_radius: Vec<f64>,
}

impl ParallaxReprojection {
    pub(crate) fn new(factory: &FactoryLensModel) -> ParallaxReprojection {
        let left_eye = factory.left_eye;
        let left_rotation = factory_eye_rotation::to_matrix(&factory.left_eye);
        let right_eye = factory.right_eye;
        let left_shear = shear(factory.left_calibration_shift_nanometres);
        let right_shear = shear(factory.right_calibration_shift_nanometres);
        let baseline = factory.baseline_millimetres / 1000.0;
        let field_limit = factory.fov_degrees / 2.0;
        let maximum_radius = factory.image_radius_pixels(ViewerEye::Right, field_limit) / right_eye.radius_90_pixels;
        let mut inverse_radius = vec![0.0_f64; INVERSE_RADIUS_SAMPLES as usize + 1];

        // Offsets change the radius on every candidate, while the lens curve
        // stays fixed. Use the same monotone factory model to tabulate its
        // inverse once, then interpolate far below the scoring precision.
        let mut low = 0.0_f64;
        for index in 1..inverse_radius.len() {
            let radius = maximum_radius * index as f64 / f64::from(INVERSE_RADIUS_SAMPLES);
            let mut high = field_limit;
            for _ in 0..32 {
                let middle = (low + high) / 2.0;
                if factory.image_radius_pixels(ViewerEye::Right, middle) / right_eye.radius_90_pixels < radius {
                    low = middle;
                } else {
                    high = middle;
                }
            }

            inverse_radius[index] = angles::to_radians(high);
        }

        ParallaxReprojection {
            factory: factory.clone(),
            left_rotation,
            left_eye,
            right_eye,
            left_shear,
            right_shear,
            baseline,
            field_limit,
            maximum_radius,
            inverse_radius,
        }
    }

    pub(crate) fn prepare(&self, pairs: &[ParallaxPair]) -> Vec<PreparedPair> {
        let mut prepared = Vec::with_capacity(pairs.len());
        let left_inverse = self.left_rotation.inverse();
        for pair in pairs {
            if let Some(left) = self.lens_ray(pair.left, &self.left_eye, self.left_shear, 0.0, 0.0) {
                prepared.push(PreparedPair { pair: *pair, left_ray: left_inverse.apply(left) });
            }
        }

        prepared
    }

    fn right_lens_ray(&self, prepared: &PreparedPair, adjustment: &EyeAdjustment) -> Option<ViewDirection> {
        self.lens_ray(prepared.pair.right, &self.right_eye, self.right_shear, adjustment.shift_x, adjustment.shift_y)
    }

    /// Directions shared by every rotation tested at the same lens centre, in feature order.
    pub(crate) fn prepare_right_rays<'a>(
        &self,
        pairs: &'a [PreparedPair],
        adjustment: &EyeAdjustment,
    ) -> Vec<(&'a PreparedPair, ViewDirection)> {
        pairs.iter().filter_map(|pair| self.right_lens_ray(pair, adjustment).map(|ray| (pair, ray))).collect()
    }

    /// `ErrorSquared(prepared, adjustment, useMidpoint)`; the C# default of `use_midpoint` is false.
    pub(crate) fn error_squared(&self, prepared: &PreparedPair, adjustment: &EyeAdjustment, use_midpoint: bool) -> f64 {
        let Some(ray) = self.right_lens_ray(prepared, adjustment) else {
            return f64::INFINITY;
        };
        self.error_squared_from_lens_ray(prepared, ray, adjustment, use_midpoint)
    }

    pub(crate) fn error_squared_from_lens_ray(
        &self,
        prepared: &PreparedPair,
        ray: ViewDirection,
        adjustment: &EyeAdjustment,
        use_midpoint: bool,
    ) -> f64 {
        let right = adjustment.right_inverse.apply(ray);
        let left = prepared.left_ray;
        let cross_product = cross(left, right);
        let denominator = dot(cross_product, cross_product);
        if !(denominator > 0.0) || left.forward == 0.0 || right.forward == 0.0 {
            return f64::INFINITY;
        }

        let separation = ViewDirection::new(self.baseline, 0.0, 0.0);
        let left_distance = dot(cross(separation, right), cross_product) / denominator;
        let right_distance = dot(cross(separation, left), cross_product) / denominator;
        let depth = (left_distance * left.forward + right_distance * right.forward) / 2.0;
        if !(depth > MINIMUM_DEPTH && depth < MAXIMUM_DEPTH) {
            return f64::INFINITY;
        }

        let from_right;
        let from_left;
        if use_midpoint {
            let middle_x = (left_distance * left.right + right_distance * right.right) / 2.0;
            let middle_y = (left_distance * left.up + right_distance * right.up) / 2.0;
            from_right = ViewDirection::new(middle_x - self.baseline / 2.0, middle_y, depth);
            from_left = ViewDirection::new(middle_x + self.baseline / 2.0, middle_y, depth);
        } else {
            let left_at_depth = depth / left.forward;
            let right_at_depth = depth / right.forward;
            from_right = ViewDirection::new(left_at_depth * left.right - self.baseline, left_at_depth * left.up, depth);
            from_left = ViewDirection::new(right_at_depth * right.right + self.baseline, right_at_depth * right.up, depth);
        }

        let lens_right = adjustment.right_rotation.apply(from_right);
        let lens_left = self.left_rotation.apply(from_left);
        let predicted_right = self.project(ViewerEye::Right, lens_right, self.right_shear);
        let predicted_left = self.project(ViewerEye::Left, lens_left, self.left_shear);
        if !self.inside_eye(predicted_right, ViewerEye::Right, adjustment.shift_x, adjustment.shift_y)
            || !self.inside_eye(predicted_left, ViewerEye::Left, 0.0, 0.0)
        {
            return f64::INFINITY;
        }

        (signed_pixel_distance_squared(prepared.pair.left, predicted_left, 0.0, 0.0)
            + signed_pixel_distance_squared(prepared.pair.right, predicted_right, adjustment.shift_x, adjustment.shift_y))
            / 2.0
    }

    pub(crate) fn epipolar_error_degrees(&self, prepared: &PreparedPair, adjustment: &EyeAdjustment) -> f64 {
        let Some(ray) = self.right_lens_ray(prepared, adjustment) else {
            return f64::INFINITY;
        };

        let right = adjustment.right_inverse.apply(ray);
        let left = prepared.left_ray;
        let difference = cmath::atan2(left.up, left.forward) - cmath::atan2(right.up, right.forward);
        angles::to_degrees(ieee_remainder(difference, 2.0 * std::f64::consts::PI)).abs()
    }

    fn inside_eye(&self, sample: SourcePixel, eye: ViewerEye, shift_x: f64, shift_y: f64) -> bool {
        let halfway = self.factory.frame_width_pixels / 2;
        let right_half = self.factory.eye_in_right_half_of_frame() == eye;
        let x = sample.x_pixels + shift_x;
        let y = sample.y_pixels + shift_y;
        sample.field_angle_degrees <= self.field_limit
            && x >= f64::from(if right_half { halfway } else { 0 })
            && x < f64::from(if right_half { self.factory.frame_width_pixels } else { halfway })
            && y >= 0.0
            && y < f64::from(self.factory.frame_height_pixels)
    }

    fn project(&self, eye: ViewerEye, lens: ViewDirection, shear: (f64, f64)) -> SourcePixel {
        self.factory.project_lens_direction_to_source(
            eye,
            lens.right - shear.0 * lens.forward,
            lens.up - shear.1 * lens.forward,
            lens.forward,
        )
    }

    fn lens_ray(
        &self,
        sample: SourcePixel,
        eye: &FactoryEyeModel,
        shear: (f64, f64),
        shift_x: f64,
        shift_y: f64,
    ) -> Option<ViewDirection> {
        let x = (sample.x_pixels - eye.center_x_pixels - shift_x) / (eye.magnify_horizontal * eye.radius_90_pixels);
        let y = -(sample.y_pixels - eye.center_y_pixels - shift_y) / (eye.magnify_vertical * eye.radius_90_pixels);
        let radius = (x * x + y * y).sqrt();
        if !(radius <= self.maximum_radius) {
            return None;
        }

        if radius == 0.0 {
            return Some(ViewDirection::new(shear.0, shear.1, 1.0));
        }

        let table_index = radius * f64::from(INVERSE_RADIUS_SAMPLES) / self.maximum_radius;
        let index = (table_index as i32).min(INVERSE_RADIUS_SAMPLES - 1);
        let entry = index as usize;
        let angle = self.inverse_radius[entry]
            + (self.inverse_radius[entry + 1] - self.inverse_radius[entry]) * (table_index - f64::from(index));
        let multiplier = cmath::sin(angle) / radius;
        let forward = cmath::cos(angle);
        Some(ViewDirection::new(x * multiplier + shear.0 * forward, y * multiplier + shear.1 * forward, forward))
    }
}

fn shear(nanometres: (i32, i32)) -> (f64, f64) {
    (f64::from(nanometres.0) * 2e-9, f64::from(nanometres.1) * 2e-9)
}

fn signed_pixel_distance_squared(measured: SourcePixel, predicted: SourcePixel, shift_x: f64, shift_y: f64) -> f64 {
    let x = measured.x_pixels - predicted.x_pixels - shift_x;
    let y = measured.y_pixels - predicted.y_pixels - shift_y;
    x * x + y * y
}

fn cross(a: ViewDirection, b: ViewDirection) -> ViewDirection {
    ViewDirection::new(
        a.up * b.forward - a.forward * b.up,
        a.forward * b.right - a.right * b.forward,
        a.right * b.up - a.up * b.right,
    )
}

fn dot(a: ViewDirection, b: ViewDirection) -> f64 {
    a.right * b.right + a.up * b.up + a.forward * b.forward
}

/// `Math.IEEERemainder`, as .NET computes it (managed code around the exact `%`).
fn ieee_remainder(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return x;
    }

    if y.is_nan() {
        return y;
    }

    let regular_mod = x % y;
    if regular_mod.is_nan() {
        return f64::NAN;
    }

    if regular_mod == 0.0 && x.is_sign_negative() {
        return -0.0;
    }

    // `Math.Sign(x)`.
    let sign = if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    };
    let alternative_result = regular_mod - (y.abs() * sign);
    if alternative_result.abs() == regular_mod.abs() {
        let division_result = x / y;
        let rounded_result = division_result.round_ties_even();
        return if rounded_result.abs() > division_result.abs() { alternative_result } else { regular_mod };
    }

    if alternative_result.abs() < regular_mod.abs() {
        alternative_result
    } else {
        regular_mod
    }
}
