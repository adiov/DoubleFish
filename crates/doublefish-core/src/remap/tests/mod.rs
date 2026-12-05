//! Ports of tests/DoubleFish.Core.Tests/Remap, one file per C# test file.
//!
//! Not ported:
//! - `CudaProcessorScopeTests.cs` (its counterpart is the test in `src/gpu.rs`).
//!   `CudaRemapMapBuilderTests.cs` is in `ffmpeg/tests/cuda_remap_map_builder_tests.rs`.
//!   `CudaDpxProjectorTests.cs`, `CudaRgb24FrameProjectorTests.cs` and the `[CudaFact]`
//!   tests of `YuvCodeTests.cs` are in `gpu_projector_tests.rs`, which is compiled with the cargo
//!   feature `gpu` only (the CUDA classes are replaced by the doublefish-gpu crate behind it).
//! - `PythonModelCrossCheckTests.cs`, `RealFootageProofTests.cs` with `LumaBlockMatcher.cs` and
//!   `ReferenceClipSupport.cs`: they read the camera sample clip through `ClipCalibration`
//!   (Calibration) and FFmpeg (the FFmpeg folder's test support), which are not ported yet.
//! - The parts of `PreciseIntegrationUnitTests.cs` that test other folders (listed in
//!   `precise_integration_unit_tests.rs`).
//!
//! `fixtures.rs` holds the lens models the C# tests get from `FactoryLensDefaults.CreateModel`,
//! and `oracle_tests.rs` compares whole maps and frames with files written by the C# engine.

pub(crate) mod dotnet_random;
mod fixtures;
pub(crate) mod remap_test_support;

mod bicubic_kernel_tests;
mod frame_resampler_tests;
#[cfg(feature = "gpu")]
pub(crate) mod gpu_projector_tests;
mod native_fisheye_preview_tests;
mod oracle_tests;
mod precise_integration_unit_tests;
mod remap_benchmark_tests;
mod remap_geometry_tests;
mod remap_mask_and_plan_tests;
mod rgb16_dpx_resampler_tests;
mod rgb24_preview_sampler_tests;
mod yuv_code_tests;
