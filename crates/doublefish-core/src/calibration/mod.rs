//! Port of `src/DoubleFish.Core/Calibration`: the camera's own lens calibration, read from a clip
//! or taken from the built-in design values, and the raw-development calibration tables.
//!
//! One file per C# file. `ClipCalibration`, `CalibratedSettings` and `FactoryLensDefaults` are in
//! the `Api` namespace in the C# and are re-exported from here.

pub mod error;

pub use error::Error;

/// Result of the Calibration functions that throw in the C#.
pub type Result<T> = std::result::Result<T, Error>;

// Exif and clip reading (one `mod` line per ported file, in alphabetical order).
pub(crate) mod camera_exif_facts;
pub(crate) mod clip_thumbnail_reader;
pub(crate) mod jpeg_exif_locator;
pub(crate) mod lens_data_block;
pub(crate) mod lens_data_block_parser;
pub(crate) mod maker_note_tags;
pub(crate) mod sensor_area_tag;
pub(crate) mod tiff_reader;

// Lens model building.
pub mod calibrated_settings;
pub mod camera_attitude;
pub mod clip_calibration;
pub(crate) mod factory_eye_rotation;
pub mod factory_lens_defaults;
pub(crate) mod factory_lens_model_builder;
pub(crate) mod lens_design_agreement;
pub(crate) mod rf_714mm_single_fisheye;

// Raw development tables.
#[cfg(feature = "color")]
pub(crate) mod raw_calibration_tables;
pub mod raw_camera_profile;
pub(crate) mod raw_chromatic_aberration;
pub(crate) mod raw_frame_metadata;
pub(crate) mod raw_lens_profile;
pub(crate) mod raw_optical_corrections;
pub(crate) mod raw_shooting_settings;

// `pub(crate)`: the tests of `api` and `projection` use `tests::synthetic_clip` too.
#[cfg(test)]
pub(crate) mod tests;