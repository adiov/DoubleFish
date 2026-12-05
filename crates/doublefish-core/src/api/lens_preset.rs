//! Port of src/DoubleFish.Core/Api/LensPreset.cs.

use super::{EyeCircles, NormalizedEyeCircle};

/// Starting values for one lens (or lens and sensor format combination). The list of presets is
/// `LensPresets.All` (Lenses).
///
/// **The numbers are approximate starting points**, taken from public lens specifications and
/// our own measurements, not factory calibration. Every individual lens and camera body differs
/// by a few pixels, so the app should let the user refine the circles (or run circle detection)
/// after choosing a preset.
#[derive(Clone, Debug, PartialEq)]
pub struct LensPreset {
    /// Short stable identifier: lower case letters, digits, dashes and dots (for example
    /// "generic-dual-fisheye-190" or "rf-5.2mm-f2.8-l-dual-fisheye"). Safe to store in settings
    /// files; it does not change when `name` is reworded.
    pub id: String,

    /// Human readable name for lists and menus. May contain the lens model the preset is meant for.
    pub name: String,

    /// Full angle covered by each image circle's diameter, in degrees (for example 190 or 144).
    pub fov_degrees: f64,

    /// The circle in the left half of the source frame, relative to the frame size.
    pub left_circle: NormalizedEyeCircle,

    /// The circle in the right half of the source frame, relative to the frame size.
    pub right_circle: NormalizedEyeCircle,

    /// Whether footage from this lens needs `ConversionSettings::swap_eyes`. True for dual
    /// fisheye lenses whose two optical paths cross inside the lens, so that the left half of the
    /// frame holds the right-eye view. The generic presets assume two uncrossed lenses and set
    /// this to false. Default: true.
    pub swap_eyes: bool,

    /// True when the original has one fisheye circle across the full sensor width.
    pub is_single_fisheye: bool,

    /// Free text for the user: what the preset is for and how approximate it is.
    pub notes: String,
}

impl Default for LensPreset {
    fn default() -> Self {
        LensPreset {
            id: String::new(),
            name: String::new(),
            fov_degrees: 0.0,
            left_circle: NormalizedEyeCircle::default(),
            right_circle: NormalizedEyeCircle::default(),
            swap_eyes: true,
            is_single_fisheye: false,
            notes: String::new(),
        }
    }
}

impl LensPreset {
    /// Converts both circles to pixels for a source frame of the given size.
    pub fn to_pixels(&self, frame_width_pixels: i32, frame_height_pixels: i32) -> EyeCircles {
        EyeCircles::new(
            self.left_circle.to_pixels(frame_width_pixels, frame_height_pixels),
            self.right_circle.to_pixels(frame_width_pixels, frame_height_pixels),
        )
    }
}
