//! Ports of the sink tests in `modules/DoubleFish.RawPipeline/tests/DoubleFish.RawPipeline.Tests`
//! (`SinkTests.cs`, `SinkHardeningTests.cs`, `SinkStallTests.cs`), checked against the Core copy of the sink,
//! and tests of what the port adds (the native declarations, the VideoToolbox command lines).
//!
//! The tests that encode need the NVIDIA encoder and ffmpeg and are Windows only; on a machine without them
//! they print why they are skipped and pass.

mod sink_logic_tests;
// `pub(crate)`: the export tests of the `ffmpeg` module that encode through the sink share its skip rule and GPU lock.
pub(crate) mod sink_test_support;
mod video_toolbox_tests;

#[cfg(windows)]
mod native_layout_tests;
#[cfg(windows)]
mod sink_encode_tests;
#[cfg(windows)]
mod sink_hardening_encode_tests;
#[cfg(windows)]
mod sink_stall_encode_tests;
