//! Port of src/DoubleFish.Core/Lenses/LensPresets.cs.
//!
//! The built-in list of lens presets. A preset gives approximate starting values (see
//! [`LensPreset`]); pass one to `ConversionSettings::create_default`. Public entry point: it
//! lives in the Lenses folder, but in the `Api` namespace in the C#.
//!
//! **Where the numbers come from.** Circle positions are fractions of the frame (see
//! [`NormalizedEyeCircle`]), so one preset serves every recording resolution of the same sensor
//! area. They are deliberately given to two or three decimals only: individual lenses and camera
//! bodies differ by more than that, and the user is expected to run circle detection or adjust
//! the circles by eye.

use std::sync::OnceLock;

use crate::api::{ClipCalibrationResult, LensPreset, NormalizedEyeCircle};
use crate::support::dotnet_text;

/// Stable id of the preset for the RF 5.2mm F2.8 L Dual Fisheye lens.
pub const RF_52MM_ID: &str = "rf-5.2mm-f2.8-l-dual-fisheye";

/// Stable id of the preset for the RF-S 3.9mm F3.5 STM Dual Fisheye lens.
pub const RF_S_39MM_ID: &str = "rf-s-3.9mm-f3.5-stm-dual-fisheye";

/// Stable id of the RF 7–14mm single fisheye preset at the circular 7mm zoom setting.
pub const RF_714MM_WIDE_ID: &str = "rf-7-14mm-f2.8-3.5-l-fisheye-7mm";

/// Stable id of the generic 180 degree preset.
pub const GENERIC_180_ID: &str = "generic-dual-fisheye-180";

/// Stable id of the generic 190 degree preset.
pub const GENERIC_190_ID: &str = "generic-dual-fisheye-190";

/// Stable id of the generic 200 degree preset.
pub const GENERIC_200_ID: &str = "generic-dual-fisheye-200";

const REFINE_ADVICE: &str =
    "Approximate starting values: use automatic circle detection or adjust the circles by hand for your own lens and camera.";

/// All presets, in the order they should be offered to the user. The list is never empty and its
/// first entry is the recommended default. (A shared slice: the caller cannot change it.)
pub fn all() -> &'static [LensPreset] {
    static ALL: OnceLock<Vec<LensPreset>> = OnceLock::new();
    ALL.get_or_init(|| {
        vec![
            create_rf_52mm(),
            create_rf_s_39mm(),
            create_rf_714mm_wide(),
            create_generic(GENERIC_180_ID, 180.0),
            create_generic(GENERIC_190_ID, 190.0),
            create_generic(GENERIC_200_ID, 200.0),
        ]
    })
}

/// Finds a preset by its stable [`LensPreset::id`] (compared without regard to case), for example
/// when loading saved settings. Returns the preset, or `None` when no preset has that id.
pub fn find_by_id(id: &str) -> Option<&'static LensPreset> {
    all().iter().find(|preset| dotnet_text::equals_ordinal_ignore_case(&preset.id, id))
}

/// Suggests a preset when the recorded lens and focal length identify a supported single-fisheye view.
pub fn suggest_for(calibration: &ClipCalibrationResult) -> Option<&'static LensPreset> {
    if is_rf_714mm_wide(calibration.lens_name.as_deref(), calibration.focal_length_millimetres) {
        find_by_id(RF_714MM_WIDE_ID)
    } else {
        None
    }
}

pub(crate) fn is_rf_714mm_wide(lens_name: Option<&str>, focal_length_millimetres: Option<f64>) -> bool {
    focal_length_millimetres.is_some_and(|focal_length| (6.95..=7.05).contains(&focal_length)) && is_rf_714mm(lens_name)
}

pub(crate) fn is_rf_714mm(lens_name: Option<&str>) -> bool {
    lens_name.is_some_and(|lens_name| {
        let without_spaces = dotnet_text::trim(lens_name).replace(' ', "");
        starts_with_ordinal_ignore_case(&without_spaces, "RF7-14mmF2.8-3.5LFISHEYE")
    })
}

/// `text.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)`, with the same case folding as
/// [`dotnet_text::equals_ordinal_ignore_case`].
fn starts_with_ordinal_ignore_case(text: &str, prefix: &str) -> bool {
    let mut text = text.chars().flat_map(char::to_uppercase);
    prefix.chars().flat_map(char::to_uppercase).all(|character| text.next() == Some(character))
}

/// Full-frame lens, about 190 degrees per eye, recorded across the full sensor width (for example
/// 8192 x 4320 or 8192 x 4096).
///
/// The radius is an estimate from the published specifications, not a measurement: an
/// equidistant fisheye of 5.2 mm focal length puts a ray 95 degrees off axis at
/// 5.2 mm x 95 degrees in radians = 8.6 mm from the centre, which is 0.24 of a 36 mm wide sensor.
/// The two circles are assumed to sit in the middle of their halves of the frame.
fn create_rf_52mm() -> LensPreset {
    LensPreset {
        id: RF_52MM_ID.to_string(),
        name: "RF 5.2mm F2.8 L Dual Fisheye (approx. 190°)".to_string(),
        fov_degrees: 190.0,
        left_circle: NormalizedEyeCircle::new(0.25, 0.5, 0.24),
        right_circle: NormalizedEyeCircle::new(0.75, 0.5, 0.24),
        swap_eyes: true,
        notes: format!(
            "For clips recorded across the full sensor width. The circle size is estimated from the published focal length and angle of view, not measured. {REFINE_ADVICE}"
        ),
        ..LensPreset::default()
    }
}

/// APS-C lens, about 144 degrees per eye, recorded across the full sensor width.
///
/// **Radius.** Estimated the same way as for the 5.2 mm lens: an equidistant fisheye of 3.9 mm
/// focal length puts a ray 72 degrees off axis (half of 144) at 3.9 mm x 72 degrees in radians =
/// 4.90 mm from the centre, which is 0.220 of a 22.3 mm wide APS-C sensor. The **lit** circle is
/// larger than that: circle detection found a radius of about 894 pixels (0.233 of the width) on
/// a publicly available 3840 x 2160 camera original, where 0.220 is 845 pixels. So the lens
/// lights the sensor to roughly 76 degrees off axis, beyond its nominal field of view, and
/// pairing the lit radius with 144 degrees would make the whole picture about 6% too large. For
/// the same reason automatic circle detection should only be used for the circle *centres* with
/// this lens (`ConversionSettings::with_circle_centers`).
///
/// **Centres.** Placed symmetrically about the middle of the frame, at the same height. In that
/// one sample clip the circles were found at (909, 1090) and (2893, 1053): 1984 pixels apart
/// (0.517 of the width), which the preset keeps, but 19 pixels left of symmetric and 37 pixels
/// apart in height. Those offsets belong to one lens on one camera; building them into
/// everybody's default would give every other unit a vertical mismatch between the eyes, so they
/// are left out.
fn create_rf_s_39mm() -> LensPreset {
    LensPreset {
        id: RF_S_39MM_ID.to_string(),
        name: "RF-S 3.9mm F3.5 STM Dual Fisheye (approx. 144°)".to_string(),
        fov_degrees: 144.0,
        left_circle: NormalizedEyeCircle::new(0.242, 0.5, 0.220),
        right_circle: NormalizedEyeCircle::new(0.758, 0.5, 0.220),
        swap_eyes: true,
        notes: format!(
            "For 16:9 clips recorded across the full sensor width. The circle size is estimated from the published focal length and angle of view, not measured, \
             and may be off by several percent; the circles are assumed to sit symmetrically, which an individual lens does not do exactly. \
             The lens lights the sensor beyond its nominal 144°, so automatic circle detection finds a larger circle: take only the centres from it. \
             {REFINE_ADVICE}"
        ),
        ..LensPreset::default()
    }
}

fn create_rf_714mm_wide() -> LensPreset {
    // Published full-frame 7mm photos measured 0.315 to 0.317 of the frame width.
    let circle = NormalizedEyeCircle::new(0.5, 0.5, 0.316);
    LensPreset {
        id: RF_714MM_WIDE_ID.to_string(),
        name: "RF 7–14mm F2.8–3.5 L Fisheye at 7mm (approx. 190°)".to_string(),
        fov_degrees: 190.0,
        left_circle: circle,
        right_circle: circle,
        is_single_fisheye: true,
        swap_eyes: false,
        notes: "Approximate equidistant calibration for uncropped full-frame recordings at the locked 7mm stop. \
                The starting radius is measured on public samples. Detect the source circle or adjust it by hand."
            .to_string(),
    }
}

/// A lens we know nothing about except its angle: each circle is assumed to fill its half of the
/// frame exactly (centre in the middle of the half, diameter equal to half the frame width), and
/// the left half is assumed to hold the left eye, as with two separate lenses side by side.
fn create_generic(id: &str, fov_degrees: f64) -> LensPreset {
    LensPreset {
        id: id.to_string(),
        // The C# format is "0".
        name: format!("Generic dual fisheye {}°", dotnet_text::format_double_custom(fov_degrees, 0)),
        fov_degrees,
        left_circle: NormalizedEyeCircle::new(0.25, 0.5, 0.25),
        right_circle: NormalizedEyeCircle::new(0.75, 0.5, 0.25),
        swap_eyes: false,
        notes: format!(
            "Assumes each image circle exactly fills its half of the frame and that the left half holds the left eye. \
             Turn on eye swap if depth looks inverted. {REFINE_ADVICE}"
        ),
        ..LensPreset::default()
    }
}
