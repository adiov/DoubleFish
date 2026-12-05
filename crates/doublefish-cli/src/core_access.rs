//! The calls into `doublefish-core` that need items which are `pub(crate)` there.
//!
//! Not a port of a C# file. The C# engine is `internal` in places and lets the CLI in with
//! `InternalsVisibleTo`; Rust has no such door, so every use of an item that is not public yet is
//! gathered here.
//!
//! - With the cargo feature `full` each function calls the engine.
//! - Without it each function answers from what is public where that settles the question, and
//!   otherwise fails with [`CliError::unimplemented_in_port`]: an honest error, never a guessed
//!   result.

use doublefish_core::api::{ConversionSettings, ExportRequest, FactoryLensModel, MediaInfo, VideoOutputLayout};

use crate::Result;
#[cfg(not(feature = "full"))]
use crate::CliError;

/// `StabilizationLuma.LocalR5CAnalysisVersion`.
#[cfg(feature = "full")]
pub const LOCAL_R5C_ANALYSIS_VERSION: i32 = doublefish_core::corrections::stabilization_luma::LOCAL_R5C_ANALYSIS_VERSION;

/// `StabilizationLuma.LocalR5CAnalysisVersion` (never compared without `full`: the version cannot
/// be read then).
#[cfg(not(feature = "full"))]
pub const LOCAL_R5C_ANALYSIS_VERSION: i32 = -1;

/// What `inspect` prints of `Metadata.SphericalVideoMetadata`.
#[derive(Clone, Debug, PartialEq)]
pub struct SphericalVideoMetadata {
    /// `SampleEntryType`.
    pub sample_entry_type: String,
    /// `StereoModeCode`.
    pub stereo_mode_code: Option<i32>,
    /// `Stereo`, as the name of the C# enumeration value (`LeftRight`, ...).
    pub stereo: Option<String>,
    /// `HasSphericalBox`.
    pub has_spherical_box: bool,
    /// `MetadataSource`.
    pub metadata_source: Option<String>,
    /// `ProjectionType`.
    pub projection_type: Option<String>,
    /// `PoseYawDegrees`.
    pub pose_yaw_degrees: f64,
    /// `PosePitchDegrees`.
    pub pose_pitch_degrees: f64,
    /// `PoseRollDegrees`.
    pub pose_roll_degrees: f64,
    /// `BoundsTopFraction`.
    pub bounds_top_fraction: Option<f64>,
    /// `BoundsBottomFraction`.
    pub bounds_bottom_fraction: Option<f64>,
    /// `BoundsLeftFraction`.
    pub bounds_left_fraction: Option<f64>,
    /// `BoundsRightFraction`.
    pub bounds_right_fraction: Option<f64>,
    /// `DetectedLayout`.
    pub detected_layout: Option<VideoOutputLayout>,
    /// `IsVr180SideBySide`.
    pub is_vr180_side_by_side: bool,
}

/// `Vr180MetadataReader.Read(path)`.
#[cfg(feature = "full")]
pub fn read_spherical_video_metadata(path: &str) -> Result<SphericalVideoMetadata> {
    let metadata = match doublefish_core::metadata::vr180_metadata_reader::read(std::path::Path::new(path)) {
        Ok(metadata) => metadata,
        // `File.OpenRead(path)` failed: the message names the path, as .NET's does.
        Err(doublefish_core::metadata::Error::Io(error)) => return Err(crate::CliError::io_failure(&error, path)),
        Err(error) => return Err(error.into()),
    };
    Ok(SphericalVideoMetadata {
        stereo: metadata.stereo().map(|layout| format!("{layout:?}")),
        detected_layout: metadata.detected_layout(),
        is_vr180_side_by_side: metadata.is_vr180_side_by_side(),
        sample_entry_type: metadata.sample_entry_type,
        stereo_mode_code: metadata.stereo_mode_code,
        has_spherical_box: metadata.has_spherical_box,
        metadata_source: metadata.metadata_source,
        projection_type: metadata.projection_type,
        pose_yaw_degrees: metadata.pose_yaw_degrees,
        pose_pitch_degrees: metadata.pose_pitch_degrees,
        pose_roll_degrees: metadata.pose_roll_degrees,
        bounds_top_fraction: metadata.bounds_top_fraction,
        bounds_bottom_fraction: metadata.bounds_bottom_fraction,
        bounds_left_fraction: metadata.bounds_left_fraction,
        bounds_right_fraction: metadata.bounds_right_fraction,
    })
}

/// `Vr180MetadataReader.Read(path)`.
#[cfg(not(feature = "full"))]
pub fn read_spherical_video_metadata(_path: &str) -> Result<SphericalVideoMetadata> {
    Err(CliError::unimplemented_in_port("Reading the spherical metadata of a file (the 'inspect' command)"))
}

/// `settings.CanApplyRecordedOrientation(source)`.
pub fn can_apply_recorded_orientation(settings: &ConversionSettings, source: &MediaInfo) -> bool {
    #[cfg(feature = "full")]
    {
        settings.can_apply_recorded_orientation(Some(source))
    }
    #[cfg(not(feature = "full"))]
    {
        // The engine's rule, word for word, from its public parts:
        // `Projection == ProjectionMode.Precise && !IsSingleFisheye &&
        //  CameraAttitude.SupportsInvertedR5C(source, LensModel)`.
        settings.projection == doublefish_core::api::ProjectionMode::Precise
            && !settings.is_single_fisheye
            && doublefish_core::calibration::camera_attitude::supports_inverted_r5c(Some(source), settings.lens_model.as_ref())
    }
}

/// `StabilizationLuma.GetR5CAnalysisVersion(source, lens)`.
pub fn get_r5c_analysis_version(source: &MediaInfo, lens: &FactoryLensModel) -> Result<i32> {
    #[cfg(feature = "full")]
    {
        Ok(doublefish_core::corrections::stabilization_luma::get_r5c_analysis_version(source, Some(lens))?)
    }
    #[cfg(not(feature = "full"))]
    {
        let _ = (source, lens);
        Err(CliError::unimplemented_in_port("Choosing the input of the stabilization analysis (--stabilize)"))
    }
}

/// `request.GetEncodedDimensions(source)`.
pub fn get_encoded_dimensions(request: &ExportRequest, source: &MediaInfo) -> Result<(i32, i32)> {
    #[cfg(feature = "full")]
    {
        Ok(request.get_encoded_dimensions(Some(source)))
    }
    #[cfg(not(feature = "full"))]
    {
        // The public part of the rule: only the 3D 360 layout of an EOS R5 C clip can be encoded
        // at half height; every other request has the dimensions of its layout.
        if request.layout != VideoOutputLayout::Stereo360 || !source.is_r5c_dual_fisheye(request.settings.lens_model.as_ref()) {
            return Ok(request.layout.get_dimensions(request.settings.output_eye_size_pixels, request.theater_crop));
        }

        Err(CliError::unimplemented_in_port("Working out the encoded size of a 3D 360 export of an EOS R5 C clip"))
    }
}
