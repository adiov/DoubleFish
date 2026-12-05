//! Port of src/DoubleFish.Core/Remap/RemapMask.cs.
//!
//! The lens mask as plain functions of angle: how opaque the picture is at a given place in a
//! lens's field. Opacity 1 = picture, 0 = black.
//!
//! The mask is attached to the **lens**, not to the output picture: the angle is measured from
//! the lens axis after all rotations, so turning the horizon moves the black border with the
//! picture content.

use crate::api::{ConversionSettings, FactoryLensModel};
use crate::support::dotnet_math;

/// How the edge of the lens's field of view is drawn in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RemapMaskMode {
    /// No mask: everything the lens model can place on the source frame is shown, including the
    /// dark surround of the image circle (up to
    /// [`FactoryLensModel::FIELD_ANGLE_CLAMP_MARGIN_DEGREES`] beyond the field of view).
    None = 0,

    /// The picture ends abruptly at half the field of view (70 degrees off axis for a 140 degree lens).
    HardEdge = 1,

    /// The picture is whole up to [`FEATHER_WIDTH_DEGREES`] inside half the field of view and
    /// fades evenly to black at half the field of view (68 to 70 degrees off axis for a 140
    /// degree lens). The default of `RemapEyeRequest`.
    Feathered = 2,
}

/// Width of the fade of [`RemapMaskMode::Feathered`], in degrees of field angle measured from the
/// lens axis. The fade ends exactly at half the field of view. (As a full cone the fade takes the
/// last 4 degrees of the field of view, 2 on each side.)
pub const FEATHER_WIDTH_DEGREES: f64 = ConversionSettings::LENS_MASK_FEATHER_FOV_DEGREES / 2.0;

/// Start of the sideways fade that hides the neighbouring lens, as a horizontal field position:
/// field angle / 90 degrees, times the cosine of the direction around the axis. 0.908 is 81.7
/// degrees to the side on the horizontal centre line.
///
/// **Origin and status.** Both limits are taken from the reference study, not derived or measured
/// here (see the C# file). The fade is applied by default in precise projection for every lens
/// wider than a half sphere unless the mask is off (`PreciseRemapRequests`).
pub const NEIGHBOUR_LENS_FADE_START: f64 = 0.908;

/// End of the sideways fade (opacity 0 from here outwards): 0.930 is 83.7 degrees to the side.
pub const NEIGHBOUR_LENS_FADE_END: f64 = 0.930;

/// The field angle at which the normalised field position is 1.
const QUARTER_TURN_DEGREES: f64 = 90.0;

/// A lens can only see its neighbour when it looks further than straight sideways, i.e. beyond a half sphere.
const HALF_SPHERE_FOV_DEGREES: f64 = 180.0;

/// True for a lens whose field of view exceeds a half sphere, so that the other lens of the pair
/// appears at the side of its picture (the RF 5.2mm with 190 degrees). For such a lens set
/// `RemapEyeRequest::hide_neighbour_lens` together with the mask.
pub fn lens_sees_its_neighbour(lens_model: &FactoryLensModel) -> bool {
    lens_model.fov_degrees > HALF_SPHERE_FOV_DEGREES
}

/// Opacity of the round mask at a given angle from the lens axis: 1 inside, 0 outside, in between
/// on the fade of [`RemapMaskMode::Feathered`]. `fov_degrees` is the full field of view of the lens.
pub fn circle_opacity(mode: RemapMaskMode, field_angle_degrees: f64, fov_degrees: f64) -> f64 {
    let edge_degrees = fov_degrees / 2.0;
    match mode {
        RemapMaskMode::None => 1.0,
        RemapMaskMode::HardEdge => {
            if field_angle_degrees <= edge_degrees {
                1.0
            } else {
                0.0
            }
        }
        RemapMaskMode::Feathered => {
            let fade_start_degrees = edge_degrees - FEATHER_WIDTH_DEGREES;
            dotnet_math::clamp((edge_degrees - field_angle_degrees) / (edge_degrees - fade_start_degrees), 0.0, 1.0)
        }
    }
}

/// Opacity of the sideways mask that hides the neighbouring lens. It depends only on how far to
/// the left or right of the lens axis the ray lies: a pair of vertical bands, one on each side.
/// `cosine_around_axis` is the cosine of the ray's direction around the lens axis (1 = exactly to
/// the right, 0 = exactly up or down, -1 = exactly to the left). 1 below
/// [`NEIGHBOUR_LENS_FADE_START`], 0 from [`NEIGHBOUR_LENS_FADE_END`], linear in between.
pub fn neighbour_lens_opacity(field_angle_degrees: f64, cosine_around_axis: f64) -> f64 {
    let horizontal_field_position = (field_angle_degrees / QUARTER_TURN_DEGREES * cosine_around_axis).abs();
    dotnet_math::clamp(
        (NEIGHBOUR_LENS_FADE_END - horizontal_field_position) / (NEIGHBOUR_LENS_FADE_END - NEIGHBOUR_LENS_FADE_START),
        0.0,
        1.0,
    )
}
