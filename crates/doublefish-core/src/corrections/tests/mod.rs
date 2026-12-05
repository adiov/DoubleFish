//! Ports of the Corrections tests of `tests/DoubleFish.Core.Tests` (they sit in its `Calibration`
//! folder), one file per C# test file.

mod stabilization_path_tests;

// The parallax file group.
// What they share; `pub(crate)` because the oracle tests inside the ported files use it too.
pub(crate) mod parallax_test_support;

mod automatic_correction_math_parallax_tests;
mod eos_vr_clip_sidecar_tests;
mod optical_centre_follows_parallax_tests;
mod parallax_search_tests;
mod parallax_sidecar_tests;
mod r5c_mp4_parallax_display_assist_tests;
mod raw_bayer_analysis_tests;
mod recorded_log_parallax_raster_tests;

// Not a port: the file group against reference files written by the C# engine.
mod parallax_oracle_tests;

// The stabilization file group.
mod automatic_correction_math_tests;
mod eos_movie_gyro_tests;
mod hybrid_gyro_trajectory_tests;
mod mp4_stabilization_luma_tests;
mod numerics_tests;
mod recorded_gyro_oracle_tests;
mod stabilization_chain_oracle_tests;
mod stabilization_members_oracle_tests;
mod stabilization_oracle;

// The members that read a clip: the Cinema RAW Light classes with in-memory stand-ins behind the
// traits of `seams`, the classes themselves on a real clip (`raw_clip_oracle_tests`), and the
// FFmpeg members on recorded media. Not ports, except `video_parallax_tests`
// (tests/DoubleFish.Core.Tests/FFmpeg/VideoParallaxTests.cs).
mod ffmpeg_end_to_end_oracle_tests;
mod parallax_seams_oracle_tests;
mod raw_clip_oracle_tests;
mod seam_fakes;
mod stabilization_seams_oracle_tests;
mod video_parallax_tests;
