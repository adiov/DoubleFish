//! Port of src/DoubleFish.Core/Projection/EyeCropPlan.cs.

use super::{Error, Result};
use crate::api::EyeCalibration;
use crate::support::dotnet_math;

const MAX_FOV_DEGREES: f64 = 360.0;

/// How one image circle is cut out of the source frame for the `v360` filter: black borders
/// where the circle leaves the frame, a rectangle around the circle at even pixel positions (so
/// that chroma-subsampled formats need no rounding), the angle that rectangle spans, and how far
/// the true circle centre lies off the rectangle's centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EyeCropPlan {
    pub(crate) pad_left_pixels: i32,
    pub(crate) pad_top_pixels: i32,
    pub(crate) pad_right_pixels: i32,
    pub(crate) pad_bottom_pixels: i32,
    pub(crate) crop_x_pixels: i32,
    pub(crate) crop_y_pixels: i32,
    pub(crate) crop_width_pixels: i32,
    pub(crate) crop_height_pixels: i32,
    pub(crate) horizontal_edge_to_edge_fov_degrees: f64,
    pub(crate) vertical_edge_to_edge_fov_degrees: f64,
    pub(crate) axis_offset_x_pixels: f64,
    pub(crate) axis_offset_y_pixels: f64,
}

impl EyeCropPlan {
    /// The crop is only shrunk before the remap when the size that matches the output's detail
    /// is at most this share of it; a smaller shrink would only soften the picture.
    pub(crate) const LARGEST_WORTHWHILE_SHRINK_FACTOR: f64 = 0.9;

    pub(crate) fn needs_padding(&self) -> bool {
        self.pad_left_pixels > 0 || self.pad_top_pixels > 0 || self.pad_right_pixels > 0 || self.pad_bottom_pixels > 0
    }

    /// How far the true lens axis lies to the right of the crop's centre, as an angle.
    pub(crate) fn axis_offset_right_degrees(&self) -> f64 {
        self.axis_offset_x_pixels * self.horizontal_edge_to_edge_fov_degrees / f64::from(self.crop_width_pixels)
    }

    /// How far the true lens axis lies below the crop's centre, as an angle.
    pub(crate) fn axis_offset_down_degrees(&self) -> f64 {
        self.axis_offset_y_pixels * self.vertical_edge_to_edge_fov_degrees / f64::from(self.crop_height_pixels)
    }

    pub(crate) fn create(eye: &EyeCalibration, frame_width_pixels: i32, frame_height_pixels: i32) -> Result<EyeCropPlan> {
        Error::throw_if_less_than(frame_width_pixels, 1, "frameWidthPixels")?;
        Error::throw_if_less_than(frame_height_pixels, 1, "frameHeightPixels")?;
        if !eye.radius_pixels.is_finite() || eye.radius_pixels <= 0.0 {
            return Err(Error::argument("The circle radius must be a positive number.", "eye"));
        }

        if !eye.center_x_pixels.is_finite() || !eye.center_y_pixels.is_finite() {
            return Err(Error::argument("The circle centre must be a finite number.", "eye"));
        }

        if !eye.fov_degrees.is_finite() || eye.fov_degrees <= 0.0 {
            return Err(Error::argument("The field of view must be a positive number.", "eye"));
        }

        // Pixel coordinates have the frame's top-left corner at (0, 0), so a
        // rectangle whose left edge is at whole pixel x and whose half-width
        // is h has its centre at x + h.
        let center_x = round_to_whole(eye.center_x_pixels)?;
        let center_y = round_to_whole(eye.center_y_pixels)?;
        let half_width = choose_half_size(eye.radius_pixels, center_x)?;
        let half_height = choose_half_size(eye.radius_pixels, center_y)?;

        // The C# does this arithmetic unchecked.
        let left = center_x.wrapping_sub(half_width); // even by the choice of halfWidth
        let top = center_y.wrapping_sub(half_height); // even by the choice of halfHeight
        let right = left.wrapping_add(half_width.wrapping_mul(2));
        let bottom = top.wrapping_add(half_height.wrapping_mul(2));

        let pad_left = left.wrapping_neg().max(0);
        let pad_top = top.wrapping_neg().max(0);
        let pad_right = round_up_to_even(right.wrapping_sub(frame_width_pixels).max(0));
        let pad_bottom = round_up_to_even(bottom.wrapping_sub(frame_height_pixels).max(0));

        // The rectangle is a little wider or narrower than the circle, so it
        // spans proportionally more or less angle (equidistant fisheye:
        // angle is proportional to distance from the centre).
        let degrees_per_pixel = eye.fov_degrees / (2.0 * eye.radius_pixels);

        Ok(EyeCropPlan {
            pad_left_pixels: pad_left,
            pad_top_pixels: pad_top,
            pad_right_pixels: pad_right,
            pad_bottom_pixels: pad_bottom,
            crop_x_pixels: left.wrapping_add(pad_left),
            crop_y_pixels: top.wrapping_add(pad_top),
            crop_width_pixels: half_width.wrapping_mul(2),
            crop_height_pixels: half_height.wrapping_mul(2),
            horizontal_edge_to_edge_fov_degrees: f64::from(half_width.wrapping_mul(2)) * degrees_per_pixel,
            vertical_edge_to_edge_fov_degrees: f64::from(half_height.wrapping_mul(2)) * degrees_per_pixel,
            axis_offset_x_pixels: eye.center_x_pixels - f64::from(center_x),
            axis_offset_y_pixels: eye.center_y_pixels - f64::from(center_y),
        })
    }

    /// The field of view to tell `v360` for an input of the given size. v360 takes a fisheye
    /// input's field of view to span the N - 1 steps from the first pixel's centre to the last
    /// one's, not the N pixels from edge to edge. Limited to a full turn.
    pub(crate) fn get_v360_input_fov_degrees(edge_to_edge_fov_degrees: f64, v360_input_size_pixels: i32) -> Result<f64> {
        Error::throw_if_less_than(v360_input_size_pixels, 2, "v360InputSizePixels")?;
        let centre_to_centre_fov_degrees =
            edge_to_edge_fov_degrees * f64::from(v360_input_size_pixels - 1) / f64::from(v360_input_size_pixels);
        Ok(dotnet_math::min(MAX_FOV_DEGREES, centre_to_centre_fov_degrees))
    }

    /// The size (width, height) at which the crop goes into `v360`: the crop itself, or smaller
    /// when the output has far fewer pixels per degree than the crop (a preview), so that v360
    /// does not have to skip source pixels.
    pub(crate) fn get_v360_input_size_pixels(&self, output_eye_size_pixels: i32) -> (i32, i32) {
        (
            match_output_detail(output_eye_size_pixels, self.horizontal_edge_to_edge_fov_degrees, self.crop_width_pixels),
            match_output_detail(output_eye_size_pixels, self.vertical_edge_to_edge_fov_degrees, self.crop_height_pixels),
        )
    }
}

fn match_output_detail(output_eye_size_pixels: i32, edge_to_edge_fov_degrees: f64, crop_size_pixels: i32) -> i32 {
    const OUTPUT_FOV_DEGREES: f64 = 180.0;
    let matching_size_pixels = f64::from(output_eye_size_pixels) * edge_to_edge_fov_degrees / OUTPUT_FOV_DEGREES;
    if matching_size_pixels > f64::from(crop_size_pixels) * EyeCropPlan::LARGEST_WORTHWHILE_SHRINK_FACTOR {
        return crop_size_pixels;
    }

    let even_size_pixels = round_up_to_even(matching_size_pixels.ceil() as i32);
    even_size_pixels.clamp(2, crop_size_pixels)
}

fn choose_half_size(radius_pixels: f64, center_pixel: i32) -> Result<i32> {
    let half_size = round_to_whole(radius_pixels)?.max(1);
    let edge_is_even = (center_pixel.wrapping_sub(half_size) & 1) == 0;
    if edge_is_even {
        return Ok(half_size);
    }

    // Step to the neighbouring whole number on the side the true radius lies.
    let radius_is_above = radius_pixels >= f64::from(half_size);
    Ok(if radius_is_above || half_size == 1 { half_size.wrapping_add(1) } else { half_size - 1 })
}

/// `checked((int)Math.Round(value, MidpointRounding.AwayFromZero))`.
fn round_to_whole(value: f64) -> Result<i32> {
    let rounded = value.round();
    if rounded > -2_147_483_649.0 && rounded < 2_147_483_648.0 {
        Ok(rounded as i32)
    } else {
        Err(Error::Overflow)
    }
}

fn round_up_to_even(value: i32) -> i32 {
    value.wrapping_add(value & 1)
}
