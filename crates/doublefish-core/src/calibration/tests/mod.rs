//! Tests for camera and lens calibration.

// The helper of several test files (also used by tests of `api` and `projection`).
pub(crate) mod synthetic_clip;

// Exif and clip reading. The two sample clip files also hold the finders of the sample clips
// (`sample_clip`, `rf52_sample_clip`), which other test files use.
mod exif_directory_box_clip_tests;
mod lens_data_parsing_tests;
pub(crate) mod rf52_sample_clip_tests;
pub(crate) mod sample_clip_calibration_tests;

// Lens model building.
mod auto_tilt_sign_tests;
mod calibration_review_tests;
mod clip_calibration_tests;
mod factory_defaults_and_settings_tests;
mod factory_lens_model_tests;

// Raw development tables.
#[cfg(feature = "color")]
mod raw_calibration_tables_tests;
mod raw_camera_profile_tests;
mod raw_chromatic_aberration_tests;
mod raw_frame_metadata_tests;
mod raw_lens_profile_tests;
