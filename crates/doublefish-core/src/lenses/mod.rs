//! Port of `src/DoubleFish.Core/Lenses`: the built-in lens presets and the detection of the
//! fisheye image circles in a frame.
//!
//! The C# static classes are modules with free functions. `LensPresets` and `CircleDetector` are
//! public (they are in the `Api` namespace in the C#); the rest is `internal`. Errors are the
//! cases of [`crate::api::Error`] (`CircleNotFound` and the two argument cases).

pub mod circle_detector;
pub(crate) mod circle_finder;
pub(crate) mod circle_fit;
pub(crate) mod dotnet_random;
pub mod lens_presets;
pub(crate) mod robust_circle_fitter;

#[cfg(test)]
mod tests;
