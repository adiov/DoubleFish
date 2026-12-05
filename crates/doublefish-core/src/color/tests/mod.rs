//! Ports of tests/DoubleFish.Core.Tests/Color, one file per C# test file.
//!
//! Not ported: `CudaCubeLutTests.cs`, `CudaQuickFrameDeveloperTests.cs` and `CudaRawOpticsTests.cs`
//! test the CUDA classes of `Color/Cuda`, whose counterparts live in the crate `doublefish-gpu`.

// Shared helpers.
mod ffmpeg_for_color_tests;
pub(crate) mod temporary_directory;

// Colour mathematics and LUT files.
mod cube_lut_file_tests;
mod ffmpeg_lut3d_tests;
mod hdr_view_assist_lut_tests;
mod log_curves_tests;
mod log_to_rec709_look_tests;
mod lut_provider_tests;
mod rgb_color_space_tests;

// Frame processing that needs no calibration tables.
mod hq_demosaic_tests;
mod quick_demosaic_tests;

// The EOS R5 C MP4 path.
mod r5c_avc_vertical_filter_tests;
mod r5c_mp4_display_assist_tests;
mod r5c_mp4_rgb_converter_tests;
mod r5c_mp4_view_assist_tests;

// The output tables and the colour development.
mod bt2020_log2_profile_lut_tests;
mod bt709_log2_profile_lut_tests;
mod canon709_lut_tests;
mod canon_log3_gamut_lut_tests;
mod cmt709_profile_lut_tests;
mod dci_log_profile_lut_tests;
mod dci_profile_lut_tests;
mod hdr_profile_lut_tests;
mod colour_model_tests;
mod r5c_gamut_compression_tests;
mod r5c_look_recipe_tests;
mod raw_color_tables_tests;
mod raw_transfer_tests;
mod sdr_profile_lut_tests;
mod wide_dr_profile_lut_tests;

// Frame processing that needs the calibration tables.
mod linear_hq_bayer_tests;
mod raw_color_development_tests;
