//! Ports of tests/DoubleFish.Core.Tests/FFmpeg, one file per C# test file.
//!
//! `ffmpeg_test_support` holds the shared helpers of FFmpegTestSupport.cs.

// --- The process layer and probing. ---
mod cancellation_and_concurrency_tests;
mod ffmpeg_process_tests;
pub(crate) mod ffmpeg_test_support;
mod ffprobe_json_parser_tests;
mod ffprobe_timecode_json_tests;
mod file_access_retry_tests;
mod process_layer_unit_tests;

// --- The command builders. ---
mod cuda_remap_map_builder_tests;
mod encode_rounding_bitrate_tests;
mod export_command_builder_tests;
mod export_start_timecode_tests;
mod fast_projection_ten_bit_reduction_tests;
mod precise_command_tests;
mod precise_integration_unit_tests;
mod precise_nvenc_colour_tag_tests;
mod precise_timing_tests;
mod preview_colour_tests;
mod preview_renderer_tests;
mod video_toolbox_command_tests;

// --- The export runner. ---
mod export_job_runner_tests;
mod public_api_end_to_end_tests;
mod timecode_end_to_end_tests;

// --- The previews and stills. ---
mod hevc_preview_packets_tests;
mod nvdec_preview_tests;
mod precise_benchmark_tests;
mod precise_picture_fidelity_tests;
mod video_playback_tests;

// --- The precise export. ---
mod precise_end_to_end_tests;
mod precise_nvenc_export_roads_tests;
mod precise_nvenc_sink_export_tests;
mod raw_frame_pipeline_tests;

// --- Cinema RAW Light. ---
mod cinema_raw_dng_levels_tests;
mod cinema_raw_export_tests;
mod cinema_raw_oracle_tests;
mod cinema_raw_playback_prefetch_tests;
#[cfg(feature = "gpu")]
mod gpu_development_tests;
#[cfg(feature = "gpu")]
mod gpu_projection_tests;
mod managed_cinema_raw_route_tests;
