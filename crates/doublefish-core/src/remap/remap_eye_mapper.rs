//! Port of src/DoubleFish.Core/Remap/RemapEyeMapper.cs.

use super::output_eye_geometry;
use super::remap_eye_request::RemapEyeRequest;
use super::remap_mask::{self, RemapMaskMode};
use super::remap_sample::{RemapSample, RemapSourcePosition};
use super::{Error, Result};
use crate::api::{DistortionCoefficients, FactoryLensModel, Rotation, SourcePixel, ViewerEye};
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::{cmath, dotnet_math};

/// The exact (double precision) mapping of one eye, prepared from a [`RemapEyeRequest`]: output
/// pixel in, source position and opacity out. `remap_map_builder` evaluates it once per output
/// pixel; tests use it directly to check the geometry.
///
/// The rotations of the request are multiplied into one matrix up front, so each pixel costs one
/// matrix product and one evaluation of the lens model
/// (`FactoryLensModel::project_lens_direction_to_source`, the single place where the lens formula
/// lives).
///
/// **Opacity** is the smallest of: the round mask, the neighbour-lens mask when requested, and
/// two hard limits that hold in every mask mode: 0 where the position falls off the source frame,
/// and 0 beyond the widest angle the lens model is defined for (field of view plus
/// `FactoryLensModel::FIELD_ANGLE_CLAMP_MARGIN_DEGREES`, halved).
#[derive(Clone, Debug)]
pub struct RemapEyeMapper {
    lens_model: FactoryLensModel,
    eye: ViewerEye,
    output_eye_size_pixels: i32,
    mask_mode: RemapMaskMode,
    hide_neighbour_lens: bool,
    center_shift_x_pixels: f64,
    center_shift_y_pixels: f64,
    max_modelled_field_angle_degrees: f64,
    output_to_mask: Option<RotationMatrix>,

    // Rows of the combined matrix "output direction -> lens direction", in the order right, up, forward.
    right_from_right: f64,
    right_from_up: f64,
    right_from_forward: f64,
    up_from_right: f64,
    up_from_up: f64,
    up_from_forward: f64,
    forward_from_right: f64,
    forward_from_up: f64,
    forward_from_forward: f64,
}

impl RemapEyeMapper {
    /// `CudaRemapMapBuilder.ParametersPerEye`: the length of the block [`Self::write_device_parameters`] fills.
    pub const DEVICE_PARAMETERS_PER_EYE: usize = 48;

    /// Prepares the mapping. Fails with [`Error::Argument`] when a size is out of range or an
    /// angle or shift is not a finite number.
    pub fn new(request: &RemapEyeRequest) -> Result<RemapEyeMapper> {
        if request.output_eye_size_pixels < 1 {
            return Err(Error::argument("The output eye size must be at least 1 pixel.", "request"));
        }

        if request.lens_model.frame_width_pixels > RemapSample::MAX_SOURCE_SIZE_PIXELS
            || request.lens_model.frame_height_pixels > RemapSample::MAX_SOURCE_SIZE_PIXELS
        {
            return Err(Error::argument(
                format!(
                    "Source frames larger than {} pixels on a side are not supported by the remap map.",
                    RemapSample::MAX_SOURCE_SIZE_PIXELS
                ),
                "request",
            ));
        }

        let eye_rotation = request.effective_eye_rotation();
        require_finite(&eye_rotation, "EyeRotation")?;
        require_finite(&request.horizon, "Horizon")?;
        require_finite(&request.stabilization, "Stabilization")?;
        require_finite(&request.mask_stabilization, "MaskStabilization")?;
        if !request.center_shift_x_pixels.is_finite() || !request.center_shift_y_pixels.is_finite() {
            return Err(Error::argument("The centre shift must be a finite number of pixels.", "request"));
        }

        let lens_model = request.lens_model.clone();
        let mask_mode = request.mask_mode;
        let max_modelled_field_angle_degrees =
            (lens_model.fov_degrees + FactoryLensModel::FIELD_ANGLE_CLAMP_MARGIN_DEGREES) / 2.0;

        // The horizon acts first on the viewer's direction, then the eye's own rotation.
        let mut output_to_lens =
            RotationMatrix::from_contract(&eye_rotation).multiply(&RotationMatrix::from_contract(&request.horizon));
        let mut output_to_mask = None;
        if mask_mode != RemapMaskMode::None && request.mask_stabilization != request.stabilization {
            output_to_mask = Some(if request.mask_stabilization.is_none() {
                output_to_lens
            } else {
                output_to_lens.multiply(&RotationMatrix::from_contract(&request.mask_stabilization))
            });
        }

        if !request.stabilization.is_none() {
            output_to_lens = output_to_lens.multiply(&RotationMatrix::from_contract(&request.stabilization));
        }

        if request.reflect_output {
            output_to_lens = output_to_lens.multiply(&RotationMatrix::HALF_TURN_AROUND_VIEW);
            output_to_mask = output_to_mask.map(|matrix| matrix.multiply(&RotationMatrix::HALF_TURN_AROUND_VIEW));
        }

        Ok(RemapEyeMapper {
            lens_model,
            eye: request.source_eye(),
            output_eye_size_pixels: request.output_eye_size_pixels,
            mask_mode,
            hide_neighbour_lens: request.hide_neighbour_lens && request.mask_mode != RemapMaskMode::None,
            center_shift_x_pixels: request.center_shift_x_pixels,
            center_shift_y_pixels: request.center_shift_y_pixels,
            max_modelled_field_angle_degrees,
            output_to_mask,
            right_from_right: output_to_lens.get(0, 0),
            right_from_up: output_to_lens.get(0, 1),
            right_from_forward: output_to_lens.get(0, 2),
            up_from_right: output_to_lens.get(1, 0),
            up_from_up: output_to_lens.get(1, 1),
            up_from_forward: output_to_lens.get(1, 2),
            forward_from_right: output_to_lens.get(2, 0),
            forward_from_up: output_to_lens.get(2, 1),
            forward_from_forward: output_to_lens.get(2, 2),
        })
    }

    /// Width and height of the eye's output picture, in pixels.
    pub fn output_eye_size_pixels(&self) -> i32 {
        self.output_eye_size_pixels
    }

    /// True unless the mask mode is [`RemapMaskMode::None`].
    pub fn has_lens_mask(&self) -> bool {
        self.mask_mode != RemapMaskMode::None
    }

    /// The source position and opacity for one output pixel. `column` (0 = left) and `row`
    /// (0 = top) are positions within the eye's picture; fractional values are allowed.
    pub fn locate(&self, column: f64, row: f64) -> RemapSourcePosition {
        let longitude = angles::to_radians(output_eye_geometry::longitude_degrees(column, self.output_eye_size_pixels));
        let latitude = angles::to_radians(output_eye_geometry::latitude_degrees(row, self.output_eye_size_pixels));
        self.locate_direction(cmath::sin(longitude), cmath::cos(longitude), cmath::sin(latitude), cmath::cos(latitude))
    }

    /// The same as [`Self::locate`] for a direction whose sines and cosines the caller already
    /// has (the map builder computes them once per column and once per row).
    pub fn locate_direction(
        &self,
        sin_longitude: f64,
        cos_longitude: f64,
        sin_latitude: f64,
        cos_latitude: f64,
    ) -> RemapSourcePosition {
        // Direction of the output pixel: see ViewDirection.FromLongitudeLatitude.
        let right = cos_latitude * sin_longitude;
        let up = sin_latitude;
        let forward = cos_latitude * cos_longitude;

        let lens_right = (self.right_from_right * right) + (self.right_from_up * up) + (self.right_from_forward * forward);
        let lens_up = (self.up_from_right * right) + (self.up_from_up * up) + (self.up_from_forward * forward);
        let lens_forward =
            (self.forward_from_right * right) + (self.forward_from_up * up) + (self.forward_from_forward * forward);

        let model_pixel = self.lens_model.project_lens_direction_to_source(self.eye, lens_right, lens_up, lens_forward);
        let field_angle_degrees = model_pixel.field_angle_degrees;
        let shifted = SourcePixel::new(
            model_pixel.x_pixels + self.center_shift_x_pixels,
            model_pixel.y_pixels + self.center_shift_y_pixels,
            field_angle_degrees,
        );

        // The C# test is `!(fieldAngleDegrees <= maxModelledFieldAngleDegrees) || !IsInsideFrame(shifted)`.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let opacity = if !(field_angle_degrees <= self.max_modelled_field_angle_degrees) || !self.lens_model.is_inside_frame(shifted) {
            // Also taken for a NaN angle or position: both comparisons are then false.
            0.0
        } else {
            let mut mask_field_angle = field_angle_degrees;
            if let Some(mask_matrix) = &self.output_to_mask {
                let mask_direction = mask_matrix.apply(ViewDirection::new(right, up, forward));
                let mask_right = mask_direction.right;
                let mask_up = mask_direction.up;
                mask_field_angle = angles::to_degrees(cmath::atan2(
                    (mask_right * mask_right + mask_up * mask_up).sqrt(),
                    mask_direction.forward,
                ));
            }

            let mut mask_opacity = remap_mask::circle_opacity(self.mask_mode, mask_field_angle, self.lens_model.fov_degrees);
            if self.hide_neighbour_lens {
                // The neighbouring lens moves with the picture; the slow mask rotation applies to the circle.
                let sideways_length = ((lens_right * lens_right) + (lens_up * lens_up)).sqrt();
                let cosine_around_axis = if sideways_length > 0.0 { lens_right / sideways_length } else { 0.0 };
                mask_opacity = dotnet_math::min(
                    mask_opacity,
                    remap_mask::neighbour_lens_opacity(field_angle_degrees, cosine_around_axis),
                );
            }

            mask_opacity
        };

        RemapSourcePosition::new(shifted.x_pixel_index(), shifted.y_pixel_index(), opacity, field_angle_degrees)
    }

    /// Writes everything [`Self::locate_direction`] uses as the block of
    /// [`Self::DEVICE_PARAMETERS_PER_EYE`] numbers that the map kernel (BuildMap.cu) reads; the
    /// layout is the enum at the top of that file.
    // GPU seam: doublefish-gpu (the device map builder reads this block: `CudaRemapMapBuilder` in
    // the C#, `gpu_projectors::GpuMapBuilder` with the cargo feature `gpu`).
    pub fn write_device_parameters(&self, block: &mut [f64]) -> Result<()> {
        if block.len() != Self::DEVICE_PARAMETERS_PER_EYE {
            return Err(Error::argument("The block has the wrong length.", "block"));
        }

        block.fill(0.0);
        block[0] = self.right_from_right;
        block[1] = self.right_from_up;
        block[2] = self.right_from_forward;
        block[3] = self.up_from_right;
        block[4] = self.up_from_up;
        block[5] = self.up_from_forward;
        block[6] = self.forward_from_right;
        block[7] = self.forward_from_up;
        block[8] = self.forward_from_forward;
        if let Some(mask_matrix) = &self.output_to_mask {
            for index in 0..9 {
                block[9 + index] = mask_matrix.get(index / 3, index % 3);
            }

            block[18] = 1.0;
        }

        block[19] = match self.mask_mode {
            RemapMaskMode::None => 0.0,
            RemapMaskMode::HardEdge => 1.0,
            RemapMaskMode::Feathered => 2.0,
        };
        block[20] = if self.hide_neighbour_lens { 1.0 } else { 0.0 };
        let eye_model = self.lens_model.get_eye(self.eye);
        block[21] = eye_model.center_x_pixels;
        block[22] = eye_model.center_y_pixels;
        block[23] = eye_model.radius_90_pixels;
        block[24] = eye_model.magnify_horizontal;
        block[25] = eye_model.magnify_vertical;
        let coefficients = self.lens_model.distortion_percent_coefficients.as_slice();
        block[26..26 + DistortionCoefficients::COEFFICIENT_COUNT]
            .copy_from_slice(&coefficients[..DistortionCoefficients::COEFFICIENT_COUNT]);

        block[32] = self.lens_model.fov_degrees;
        block[33] = f64::from(self.lens_model.frame_width_pixels);
        block[34] = f64::from(self.lens_model.frame_height_pixels);
        block[35] = self.center_shift_x_pixels;
        block[36] = self.center_shift_y_pixels;
        block[37] = remap_mask::FEATHER_WIDTH_DEGREES;
        block[38] = remap_mask::NEIGHBOUR_LENS_FADE_START;
        block[39] = remap_mask::NEIGHBOUR_LENS_FADE_END;
        block[40] = self.max_modelled_field_angle_degrees;
        block[41] = FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS;
        Ok(())
    }
}

fn require_finite(rotation: &Rotation, name: &'static str) -> Result<()> {
    if !rotation.yaw_degrees.is_finite() || !rotation.pitch_degrees.is_finite() || !rotation.roll_degrees.is_finite() {
        return Err(Error::argument("Rotation angles must be finite numbers.", name));
    }

    Ok(())
}
