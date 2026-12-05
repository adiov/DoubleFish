//! Port of src/DoubleFish.Core/Api/ColorTransform.cs.

use super::Error;
use crate::support::dotnet_text;

/// Which kind of colour processing a [`ColorTransform`] asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ColorTransformKind {
    /// Leave colours untouched.
    #[default]
    None = 0,

    /// One of the conversions shipped with the engine, named by [`ColorTransform::built_in`].
    BuiltIn = 1,

    /// A 3D LUT file in .cube format supplied by the user, named by [`ColorTransform::custom_cube_lut_path`].
    CustomCubeLut = 2,
}

/// The built-in conversions to standard dynamic range Rec.709. They use published colour
/// mathematics and generate their LUTs from source code.
///
/// Pick the entry that matches how the clip was recorded: first the log curve, then the colour
/// gamut that was selected in the camera. The numeric values are stable and may be stored in
/// settings files; new entries are only ever appended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BuiltInColorTransform {
    /// Canon Log 3 curve recorded with the Cinema Gamut colour space, to Rec.709.
    #[default]
    CanonLog3CinemaGamutToRec709 = 0,

    /// Canon Log 3 curve recorded with the BT.2020 colour space, to Rec.709.
    CanonLog3Rec2020ToRec709 = 1,

    /// Canon Log 3 curve recorded with the BT.709 colour space, to Rec.709 (tone curve only, no gamut change).
    CanonLog3Rec709ToRec709 = 2,

    /// Original Canon Log curve recorded with the BT.709 colour space, to Rec.709 (tone curve only, no gamut change).
    CanonLogRec709ToRec709 = 3,

    /// Canon Log 2 curve recorded with the Cinema Gamut colour space, to Rec.709.
    CanonLog2CinemaGamutToRec709 = 4,

    /// BT.2020 PQ display assist for a Rec.709 monitor.
    Bt2020PqToRec709 = 5,

    /// BT.2020 HLG display assist for a Rec.709 monitor.
    Bt2020HlgToRec709 = 6,

    /// Display assist for EOS R5 C MP4 recorded in full-range Canon Log 3 and Cinema Gamut.
    CanonLog3CinemaGamutViewAssist = 7,

    /// Display assist for EOS R5 C MP4 recorded in full-range Canon Log 3 and BT.709.
    CanonLog3Rec709ViewAssist = 8,

    /// Display assist for EOS R5 C MP4 recorded in full-range Canon Log 3 and BT.2020.
    CanonLog3Rec2020ViewAssist = 9,
}

/// The colour processing selected for both eyes. Create values with [`ColorTransform::none`],
/// [`ColorTransform::from_built_in`] or [`ColorTransform::from_cube_lut`]; the three plain
/// fields exist so that the value is easy to store in a settings file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColorTransform {
    /// What kind of processing this is. Decides which of the other two fields is meaningful.
    pub kind: ColorTransformKind,

    /// The shipped conversion to use. Only meaningful when `kind` is [`ColorTransformKind::BuiltIn`].
    pub built_in: BuiltInColorTransform,

    /// Full path of the user's .cube 3D LUT file. Only meaningful (and then required) when
    /// `kind` is [`ColorTransformKind::CustomCubeLut`]; `None` otherwise.
    pub custom_cube_lut_path: Option<String>,
}

impl ColorTransform {
    /// No colour processing: the output keeps the source's colours and tags. (`ColorTransform.None`.)
    pub fn none() -> ColorTransform {
        ColorTransform::default()
    }

    /// Use one of the conversions shipped with the engine.
    pub fn from_built_in(built_in: BuiltInColorTransform) -> ColorTransform {
        ColorTransform { kind: ColorTransformKind::BuiltIn, built_in, custom_cube_lut_path: None }
    }

    /// Use a 3D LUT in .cube format supplied by the user: the full path of the .cube file.
    pub fn from_cube_lut(cube_lut_path: &str) -> Result<ColorTransform, Error> {
        if cube_lut_path.is_empty() {
            return Err(Error::argument("The value cannot be an empty string.", "cubeLutPath"));
        }

        if dotnet_text::is_null_or_white_space(Some(cube_lut_path)) {
            return Err(Error::argument(
                "The value cannot be an empty string or composed entirely of whitespace.",
                "cubeLutPath",
            ));
        }

        Ok(ColorTransform {
            kind: ColorTransformKind::CustomCubeLut,
            built_in: BuiltInColorTransform::default(),
            custom_cube_lut_path: Some(cube_lut_path.to_string()),
        })
    }
}
