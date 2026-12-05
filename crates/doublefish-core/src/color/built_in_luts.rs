//! Port of src/DoubleFish.Core/Color/BuiltInLuts.cs.
//!
//! Maps each built-in colour transform to its generated LUT and cache name.

use super::cube_lut::{argument_out_of_range_with_value, CubeLut};
use super::log_curves::LogCurve;
use super::log_to_rec709_look::LogSourceFormat;
use super::rgb_color_space::RgbColorSpace;
use super::{hdr_view_assist_lut_generator, log3_view_assist_lut_generator, log_to_rec709_lut_generator, Result};
use crate::api::BuiltInColorTransform;

pub(crate) fn is_hdr_view_assist(built_in: BuiltInColorTransform) -> bool {
    matches!(built_in, BuiltInColorTransform::Bt2020PqToRec709 | BuiltInColorTransform::Bt2020HlgToRec709)
}

pub(crate) fn is_view_assist(built_in: BuiltInColorTransform) -> bool {
    is_hdr_view_assist(built_in)
        || matches!(
            built_in,
            BuiltInColorTransform::CanonLog3CinemaGamutViewAssist
                | BuiltInColorTransform::CanonLog3Rec709ViewAssist
                | BuiltInColorTransform::CanonLog3Rec2020ViewAssist
        )
}

/// Generates the LUT of a built-in colour transform with `size` grid points per axis.
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] for a size a [`CubeLut`] cannot have.
pub(crate) fn generate(built_in: BuiltInColorTransform, size: i32) -> Result<CubeLut> {
    match built_in {
        BuiltInColorTransform::Bt2020PqToRec709 | BuiltInColorTransform::Bt2020HlgToRec709 => {
            hdr_view_assist_lut_generator::generate(built_in, size)
        }
        BuiltInColorTransform::CanonLog3CinemaGamutViewAssist => log3_view_assist_lut_generator::generate(size),
        BuiltInColorTransform::CanonLog3Rec709ViewAssist => {
            log3_view_assist_lut_generator::generate_for_gamut(size, &RgbColorSpace::BT709)
        }
        BuiltInColorTransform::CanonLog3Rec2020ViewAssist => {
            log3_view_assist_lut_generator::generate_for_gamut(size, &RgbColorSpace::BT2020)
        }
        _ => log_to_rec709_lut_generator::generate(&get_source_format(built_in)?, size),
    }
}

/// The recording format for a built-in Canon Log conversion.
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] when the value does not identify a supported Canon Log
/// conversion (the display assists).
pub(crate) fn get_source_format(built_in: BuiltInColorTransform) -> Result<LogSourceFormat> {
    match built_in {
        BuiltInColorTransform::CanonLog3CinemaGamutToRec709 => {
            Ok(LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::CINEMA_GAMUT))
        }
        BuiltInColorTransform::CanonLog3Rec2020ToRec709 => {
            Ok(LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::BT2020))
        }
        BuiltInColorTransform::CanonLog3Rec709ToRec709 => {
            Ok(LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::BT709))
        }
        BuiltInColorTransform::CanonLogRec709ToRec709 => {
            Ok(LogSourceFormat::new(LogCurve::CanonLog, RgbColorSpace::BT709))
        }
        BuiltInColorTransform::CanonLog2CinemaGamutToRec709 => {
            Ok(LogSourceFormat::new(LogCurve::CanonLog2, RgbColorSpace::CINEMA_GAMUT))
        }
        _ => Err(argument_out_of_range_with_value(
            "builtIn",
            &format_args!("{built_in:?}"),
            "Unknown built-in colour transform.",
        )),
    }
}

/// The readable first part of the cache file name for a built-in conversion (lower case, no
/// spaces). The grid size and a content hash are appended by `lut_provider`.
///
/// The C# throws `ArgumentOutOfRangeException` for a value that is not a member of the enum; a
/// Rust `BuiltInColorTransform` is always a member.
pub(crate) fn get_file_name_stem(built_in: BuiltInColorTransform) -> &'static str {
    match built_in {
        BuiltInColorTransform::CanonLog3CinemaGamutToRec709 => "clog3-cinemagamut-to-rec709",
        BuiltInColorTransform::CanonLog3Rec2020ToRec709 => "clog3-bt2020-to-rec709",
        BuiltInColorTransform::CanonLog3Rec709ToRec709 => "clog3-bt709-to-rec709",
        BuiltInColorTransform::CanonLogRec709ToRec709 => "clog-bt709-to-rec709",
        BuiltInColorTransform::CanonLog2CinemaGamutToRec709 => "clog2-cinemagamut-to-rec709",
        BuiltInColorTransform::Bt2020PqToRec709 => "bt2020-pq-to-rec709",
        BuiltInColorTransform::Bt2020HlgToRec709 => "bt2020-hlg-to-rec709",
        BuiltInColorTransform::CanonLog3CinemaGamutViewAssist => "clog3-cinemagamut-view-assist",
        BuiltInColorTransform::CanonLog3Rec709ViewAssist => "clog3-bt709-view-assist",
        BuiltInColorTransform::CanonLog3Rec2020ViewAssist => "clog3-bt2020-view-assist",
    }
}
