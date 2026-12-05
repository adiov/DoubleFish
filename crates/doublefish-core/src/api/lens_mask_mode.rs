//! Port of src/DoubleFish.Core/Api/LensMaskMode.cs.

/// How the picture ends at the edge of a lens's field of view (`ConversionSettings::lens_mask`).
///
/// Each output eye covers 180 by 180 degrees. A lens with a smaller field of view (the RF-S 3.9mm
/// sees 70 degrees to each side) leaves the rest of the output without picture, and what the
/// sensor recorded just outside the field of view (stray light, the lens barrel) is not part of
/// the scene. The mask decides what is shown there. Angles below are measured from the lens axis,
/// and "FOV" is the full field of view of the lens: `EyeCalibration::fov_degrees` in fast
/// projection, `FactoryLensModel::fov_degrees` in precise projection (the two are equal in
/// settings made by `CalibratedSettings.Create`). The mask is attached to the lens: rotating the
/// view moves the black surround with the picture.
///
/// **In precise projection** the remap knows exactly where the field ends, so the edge is always
/// drawn where the mode says (there is no "only when visible" rule), and beyond (FOV + 8) / 2
/// degrees or off the source frame the output is black in every mode. With `Automatic` or
/// `Feathered`, a lens that sees more than a half sphere (the RF 5.2mm, 190 degrees) also gets a
/// soft fade about 82 to 84 degrees to either side, which hides the neighbouring lens that it can
/// see there; `Off` shows it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum LensMaskMode {
    /// A sharp edge at FOV / 2: full picture up to there, black beyond. The mask is only built
    /// when the output can actually look past the lens (always for a lens of less than 180
    /// degrees; for a wider lens only when the view is turned far enough), so the common
    /// wide-lens case stays as fast as it can be. This is the default.
    #[default]
    Automatic = 0,

    /// No mask. Everything in the source frame is used as picture, including what lies outside
    /// the image circle; beyond the frame (and, in fast projection, beyond the square cut around
    /// the circle, where FFmpeg repeats the square's edge pixels) the output is whatever the
    /// remap produces. For diagnosis and for lenses that fill the output anyway.
    Off = 1,

    /// A soft edge: full picture up to (FOV - 4) / 2 degrees from the lens axis, then a linear
    /// fade that reaches black at FOV / 2 (for a 140 degree lens: full to 68 degrees, black from
    /// 70). The 4 is `ConversionSettings::LENS_MASK_FEATHER_FOV_DEGREES`. Like `Automatic` it is
    /// only built when the fade can be seen.
    Feathered = 2,

    /// A sharp field-of-view cut with both optional fades disabled.
    HardEdge = 3,
}

impl LensMaskMode {
    /// Every mode, in the order of their numbers (`Enum.GetValues<LensMaskMode>()`).
    pub const ALL: [LensMaskMode; 4] =
        [LensMaskMode::Automatic, LensMaskMode::Off, LensMaskMode::Feathered, LensMaskMode::HardEdge];
}
