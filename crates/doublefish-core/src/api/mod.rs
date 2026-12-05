//! Port of `src/DoubleFish.Core/Api`: the contract both front ends call.
//!
//! Settings records, their defaults and their validation. One file per C# file; every public
//! type is re-exported here, so callers write `doublefish_core::api::ConversionSettings`.
//!
//! What is left out until other folders are ported is marked `TODO(port)` at the place where
//! it belongs.

pub mod calibration_source;
pub mod cinema_raw_preview_scale;
pub mod clip_calibration_result;
pub mod color_transform;
pub mod conversion_settings;
pub mod distortion_coefficients;
pub mod encoder_options;
pub mod exceptions;
pub mod export_progress;
pub mod export_request;
pub mod eye_calibration;
pub mod eye_circle;
pub mod factory_eye_model;
pub mod factory_lens_design;
pub mod factory_lens_model;
pub mod ffmpeg_tool_paths;
pub mod lens_mask_mode;
pub mod lens_preset;
pub mod media_info;
pub mod projection_mode;
pub mod rational;
pub mod raw_development_settings;
pub mod rotation;
pub mod settings_problem;
// `Api.StabilizationPath` lives in the Corrections folder of the C#; `ConversionSettings` carries
// it, so it is compiled here, without the `corrections` feature.
#[path = "../corrections/stabilization_path.rs"]
pub mod stabilization_path;
pub mod timecode;
pub mod trim_range;
pub mod video_output_layout;

pub use calibration_source::{CalibrationSource, ViewerEye};
pub use cinema_raw_preview_scale::CinemaRawPreviewScale;
pub use clip_calibration_result::ClipCalibrationResult;
pub use color_transform::{BuiltInColorTransform, ColorTransform, ColorTransformKind};
pub use conversion_settings::ConversionSettings;
pub use distortion_coefficients::DistortionCoefficients;
pub use encoder_options::{AudioMode, EncoderOptions, EncoderSpeed, RateControlMode, VideoCodec};
pub use exceptions::Error;
pub use export_progress::{EncoderRoad, ExportProgress, ExportResult, ExportStage};
pub use export_request::ExportRequest;
pub use eye_calibration::EyeCalibration;
pub use eye_circle::{EyeCircle, EyeCircles, NormalizedEyeCircle};
pub use factory_eye_model::{FactoryEyeModel, SourcePixel};
pub use factory_lens_design::FactoryLensDesign;
pub use factory_lens_model::FactoryLensModel;
pub use ffmpeg_tool_paths::{FFmpegSource, FFmpegToolPaths};
pub use lens_mask_mode::LensMaskMode;
pub use lens_preset::LensPreset;
pub use media_info::{CanonLog3Mp4Gamut, MediaInfo};
pub use projection_mode::ProjectionMode;
pub use rational::Rational;
pub use raw_development_settings::{
    RawColorSpace, RawDevelopmentCapabilities, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode,
    RawWhiteBalanceSample,
};
pub use rotation::Rotation;
pub use settings_problem::{ProblemSeverity, SettingsProblem};
pub use stabilization_path::StabilizationPath;
pub use timecode::Timecode;
pub use trim_range::TrimRange;
pub use video_output_layout::{TheaterCrop, TheaterDisplayMode, VideoOutputLayout};

/// Result of the Api functions that throw in the C#.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests;
