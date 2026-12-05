//! doublefish-stabilizer: port of modules/DoubleFish.Stabilizer (the C# library `DoubleFish.Stabilizer`).
//!
//! Image-only stabilisation for dual-fisheye stereo clips: analysis (camera path from the pictures), smoothing
//! (path -> correction), application (per-frame rotation and mask rotation for the remap), trajectory files and
//! a comparison helper. What was derived from the reference application and which behaviours are deliberate is
//! described in `modules/DoubleFish.Stabilizer/README.md`.
//!
//! One module per C# source file; the public names of the C# namespace are re-exported here. C# static classes
//! are modules (`path_smoother::smooth`, `stabilization_analyzer::analyze`, `luma_frames::from_full_frame`, ...).

// The numeric loops keep the index form of the C# source, so that every operation can be compared line by line.
#![allow(clippy::needless_range_loop)]

mod analysis_options;
mod conditioning;
mod conventions;
mod dotnet;
mod error;
mod frames;
mod keypoints;
mod lens_model;
mod mat3;
mod matching;
mod parallel;
pub mod path_smoother;
pub mod reference_cache_reader;
mod rotation_solver;
pub mod stabilization_analyzer;
pub mod stabilization_application;
pub mod synthetic;
mod trajectory;
pub mod trajectory_comparison;
pub mod trajectory_file;

#[cfg(test)]
mod tests;

pub use analysis_options::{
    eligibility, AdaptedParameters, AnalysisOptions, DriftFailureBehaviour, DriftReferenceRule,
    LumaTransfer, SearchStage,
};
pub use conditioning::{InputConditioning, NoiseConditioning, NoiseEstimate};
pub use conventions::{motion_model, AxisSigns, StabilizerConventions};
pub use dotnet::{format_fixed, format_general, format_r};
pub use error::{ProviderError, StabilizerError};
pub use frames::{luma_frames, FrameProvider, LumaImage, StereoLumaFrame};
pub use lens_model::{EyeProjection, FisheyeEyeLens, StereoFisheyeLens};
pub use mat3::Mat3;
pub use parallel::CancellationToken;
pub use path_smoother::{SmoothingOptions, SmoothingWindow, ZeroWeightBehaviour};
pub use reference_cache_reader::ReferenceCacheChunk;
pub use stabilization_analyzer::{AnalysisProgress, AnalysisRequest, AnalysisResult};
pub use stabilization_application::{AppliedStabilization, FrameCorrection};
pub use trajectory::{CorrectionStrength, FrameStatus, Trajectory};
pub use trajectory_comparison::{AxisDifference, TrajectoryComparisonResult, TripleDifference};
