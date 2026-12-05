//! Port of src/DoubleFish.Core/Remap/RemapEyeRequest.cs.

use super::remap_mask::RemapMaskMode;
use crate::api::{FactoryLensModel, Rotation, ViewerEye};

/// Everything that decides where one eye of the output picture takes its pixels from. Hand it to
/// `remap_map_builder::build`.
///
/// **The output** is one square half-equirectangular picture of `output_eye_size_pixels` x
/// `output_eye_size_pixels` pixels that spans exactly 180 x 180 degrees, whatever the lens (see
/// `output_eye_geometry`).
///
/// **The chain**, for each output pixel:
///
/// ```text
/// outputDirection = direction of the pixel centre (longitude, latitude)
/// lensDirection   = EyeRotation x Horizon x Stabilization x outputDirection
/// sourcePosition  = lens model of the eye (lensDirection) + centre shift
/// ```
///
/// So the horizon correction acts first on the viewer's direction and is the same for both eyes;
/// the eye rotation then says how this lens is turned relative to the rig. Both use the
/// application's angle convention ([`Rotation`]).
///
/// The source frame size is the one the lens model belongs to; for a proxy pass
/// `FactoryLensModel::scale_to` of the model.
///
/// The C# record's `required` members are `lens_model`, `eye` and `output_eye_size_pixels`:
/// [`Self::new`] takes them, and `Default` leaves them empty for the struct update syntax.
#[derive(Clone, Debug, PartialEq)]
pub struct RemapEyeRequest {
    /// The lens: field of view, distortion, and both eyes' optics in source pixels.
    pub lens_model: FactoryLensModel,

    /// Which viewer's eye this output picture is for; selects the lens of `lens_model`.
    pub eye: ViewerEye,

    /// Turns the output through 180 degrees in its plane and exchanges its source eye.
    pub reflect_output: bool,

    /// Width and height of the eye's output picture, in pixels (for example 4096 for an 8192 x 4096 side-by-side frame).
    pub output_eye_size_pixels: i32,

    /// The complete rotation of this eye's lens relative to the rig. `None` (the default) = the
    /// factory yaw, pitch and roll stored in the lens model. Give a value to replace them; it is
    /// not added to the factory angles.
    ///
    /// The application's path does not use this member nor the two centre shifts below:
    /// `precise_remap_requests` puts the user's angles and centres into `lens_model` itself. They
    /// exist for the engine's own geometry tests, which vary one thing at a time.
    pub eye_rotation: Option<Rotation>,

    /// Horizon correction, the same for both eyes. Default: none.
    pub horizon: Rotation,

    /// Per-frame picture stabilization, applied before horizon.
    pub stabilization: Rotation,

    /// Per-frame rotation of the lens mask, applied before horizon.
    pub mask_stabilization: Rotation,

    /// Moves this eye's optical centre on the source frame, in source pixels, positive = to the
    /// right. Added to `FactoryEyeModel::center_x_pixels`. Default 0.
    pub center_shift_x_pixels: f64,

    /// Moves this eye's optical centre on the source frame, in source pixels, positive = **down** (rows grow downwards). Default 0.
    pub center_shift_y_pixels: f64,

    /// How the edge of the field of view is drawn. Default: [`RemapMaskMode::Feathered`] (the
    /// engine's own default, for tests; requests made from settings always state the mode).
    pub mask_mode: RemapMaskMode,

    /// Adds the sideways fade that hides the other lens of the pair
    /// (`remap_mask::neighbour_lens_opacity`). Only meaningful for a lens that sees more than a
    /// half sphere. Ignored when `mask_mode` is [`RemapMaskMode::None`]. Default false.
    pub hide_neighbour_lens: bool,
}

impl Default for RemapEyeRequest {
    fn default() -> Self {
        RemapEyeRequest {
            lens_model: FactoryLensModel::default(),
            eye: ViewerEye::Left,
            reflect_output: false,
            output_eye_size_pixels: 0,
            eye_rotation: None,
            horizon: Rotation::NONE,
            stabilization: Rotation::NONE,
            mask_stabilization: Rotation::NONE,
            center_shift_x_pixels: 0.0,
            center_shift_y_pixels: 0.0,
            mask_mode: RemapMaskMode::Feathered,
            hide_neighbour_lens: false,
        }
    }
}

impl RemapEyeRequest {
    /// A request with the C# record's required members and its defaults for the rest.
    pub fn new(lens_model: FactoryLensModel, eye: ViewerEye, output_eye_size_pixels: i32) -> RemapEyeRequest {
        RemapEyeRequest { lens_model, eye, output_eye_size_pixels, ..RemapEyeRequest::default() }
    }

    /// The eye of the lens model whose lens is read: the other one when the output is reflected.
    pub fn source_eye(&self) -> ViewerEye {
        if self.reflect_output {
            match self.eye {
                ViewerEye::Left => ViewerEye::Right,
                ViewerEye::Right => ViewerEye::Left,
            }
        } else {
            self.eye
        }
    }

    /// The rotation actually used for the eye: `eye_rotation`, or the factory angles of the lens
    /// model when that is `None`.
    pub fn effective_eye_rotation(&self) -> Rotation {
        if let Some(eye_rotation) = self.eye_rotation {
            return eye_rotation;
        }

        let eye_model = self.lens_model.get_eye(self.source_eye());
        Rotation::new(eye_model.yaw_degrees, eye_model.pitch_degrees, eye_model.roll_degrees)
    }
}
