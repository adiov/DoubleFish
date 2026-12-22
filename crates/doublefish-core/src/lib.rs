//! Port of `src/DoubleFish.Core`: the DoubleFish engine.
//!
//! One module per C# folder, each behind the cargo feature of the same name (see `Cargo.toml`
//! for which ones are ported and how to add one). The folders call into each other in cycles,
//! so they stay one crate; the features let a module that is still being ported be left out of
//! the build without touching the others.
//!
//! [`support`] is not a C# folder: it holds the few .NET base-class pieces the C# leans on
//! (`TimeSpan`, `CancellationToken`, invariant-culture number text, `System.IO.Path`).

// C# `internal` members are `pub(crate)` here. Until their callers (mostly in `ffmpeg` and
// `remap`) are ported, many of them are used by tests only.
#![cfg_attr(
    not(all(feature = "ffmpeg", feature = "remap", feature = "calibration")),
    allow(dead_code)
)]

pub mod gpu;
pub mod support;

pub use support::cancellation::{CancellationToken, CancellationTokenSource};
pub use support::time_span::TimeSpan;

#[cfg(feature = "api")]
pub mod api;
#[cfg(feature = "calibration")]
pub mod calibration;
#[cfg(feature = "color")]
pub mod color;
#[cfg(feature = "corrections")]
pub mod corrections;
#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;
#[cfg(feature = "imaging")]
pub mod imaging;
#[cfg(feature = "lenses")]
pub mod lenses;
#[cfg(feature = "link")]
pub mod link;
#[cfg(feature = "metadata")]
pub mod metadata;
#[cfg(feature = "projection")]
pub mod projection;
#[cfg(feature = "remap")]
pub mod remap;
#[cfg(feature = "sink")]
pub mod sink;
#[cfg(feature = "timing")]
pub mod timing;
