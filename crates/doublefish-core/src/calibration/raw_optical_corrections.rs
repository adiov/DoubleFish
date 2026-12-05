//! Port of src/DoubleFish.Core/Calibration/RawOpticalCorrections.cs.

use doublefish_crx::CrxRect;

use super::raw_lens_profile::RawLensProfile;
use crate::api::{CalibrationSource, FactoryLensModel, ViewerEye};

/// Timed lens response and optical centres on the uncropped RAW sensor. The centres are (x, y).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RawOpticalCorrections {
    pub(crate) profile: RawLensProfile,
    pub(crate) first_half_centre: (f32, f32),
    pub(crate) second_half_centre: (f32, f32),
    pub(crate) peripheral_illumination: bool,
    pub(crate) chromatic_aberration: bool,
}

impl RawOpticalCorrections {
    /// The C# default of `use_design_centres` is false.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_create(
        profile: Option<&RawLensProfile>,
        lens: Option<&FactoryLensModel>,
        coded_width: i32,
        coded_height: i32,
        picture: CrxRect,
        peripheral_illumination: bool,
        chromatic_aberration: bool,
        use_design_centres: bool,
    ) -> Option<RawOpticalCorrections> {
        let profile = profile?;
        let lens = lens?;
        // `StartsWith("RF5.2mm", StringComparison.OrdinalIgnoreCase)`: the prefix is ASCII, and no
        // other character has one of its letters as its upper case.
        let is_rf52 = lens.lens_name.as_bytes().get(..7).is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"RF5.2mm"));
        if lens.source != CalibrationSource::ClipMetadata
            || !is_rf52
            || (lens.frame_width_pixels, lens.frame_height_pixels) != (picture.width, picture.height)
            || 2 * i64::from(picture.x) + i64::from(picture.width) != i64::from(coded_width)
            || 2 * i64::from(picture.y) + i64::from(picture.height) != i64::from(coded_height)
            || (peripheral_illumination && !profile.has_peripheral_illumination())
            || (chromatic_aberration && !profile.has_chromatic_aberration())
        {
            return None;
        }

        const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
        let reference_pitch = lens.sensor_width_millimetres * NANOMETRES_PER_MILLIMETRE / f64::from(lens.frame_width_pixels);
        let sensor_pitch: f32 = profile.pitch_millimetres() as f32 * NANOMETRES_PER_MILLIMETRE as f32;
        if (reference_pitch - f64::from(sensor_pitch)).abs() > 0.5 {
            return None;
        }

        if use_design_centres && (lens.left_design_centre_nanometres.is_none() || lens.right_design_centre_nanometres.is_none()) {
            return None;
        }

        let to_coded_centre = |viewer_eye: ViewerEye| -> Option<(f32, f32)> {
            if use_design_centres {
                let (x, y) =
                    if viewer_eye == ViewerEye::Left { lens.left_design_centre_nanometres } else { lens.right_design_centre_nanometres }?;
                return Some((
                    (f64::from(coded_width) * 0.5 + f64::from(x) / f64::from(sensor_pitch)) as f32,
                    (f64::from(coded_height) * 0.5 - f64::from(y) / f64::from(sensor_pitch)) as f32,
                ));
            }

            // The RAW worker applies the calibrated offsets to the uncropped sensor midpoint using its single-precision pitch.
            let eye = lens.get_eye(viewer_eye);
            let dx = ((eye.center_x_pixels - f64::from(lens.frame_width_pixels) * 0.5) * reference_pitch).round_ties_even();
            let dy = ((eye.center_y_pixels - f64::from(lens.frame_height_pixels) * 0.5) * reference_pitch).round_ties_even();
            Some((
                (f64::from(coded_width) * 0.5 + dx / f64::from(sensor_pitch)) as f32,
                (f64::from(coded_height) * 0.5 + dy / f64::from(sensor_pitch)) as f32,
            ))
        };

        Some(RawOpticalCorrections {
            profile: profile.clone(),
            first_half_centre: to_coded_centre(lens.eye_in_left_half_of_frame())?,
            second_half_centre: to_coded_centre(lens.eye_in_right_half_of_frame())?,
            peripheral_illumination,
            chromatic_aberration,
        })
    }
}
