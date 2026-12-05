//! Port of src/DoubleFish.Core/Api/CalibrationSource.cs.

/// Where a `FactoryLensModel` came from, best first, so that an application can tell the user
/// how trustworthy the geometry is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CalibrationSource {
    /// The lens data block that the camera wrote into this clip. It holds the lens design values
    /// **and** the factory measurements of the one lens unit that shot the clip (optical centre
    /// offsets, per-eye rotation and magnification). This is the most accurate source.
    #[default]
    ClipMetadata = 0,

    /// Built-in design values for the lens model named in the clip. Right for the lens type, but
    /// without the per-unit measurements: on real units the optical centre can sit tens of pixels
    /// away from the design position.
    LensDefault = 1,

    /// Nothing usable was found. The caller falls back to lens presets, circle detection or
    /// manual adjustment.
    None = 2,
}

/// One of the viewer's two eyes. Used wherever the factory calibration is addressed, because the
/// camera's lens data is stored per eye and not per half of the frame (on these lenses the left
/// eye's picture is in the **right** half of the frame, see
/// `FactoryLensModel::left_eye_is_right_half_of_frame`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ViewerEye {
    /// The viewer's left eye.
    #[default]
    Left = 0,

    /// The viewer's right eye.
    Right = 1,
}
