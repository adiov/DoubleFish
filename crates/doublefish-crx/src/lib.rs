//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx (the assembly DoubleFish.Crx).
//!
//! Decoder for the frames of a Cinema RAW Light `.CRM` file: ISO base media container reader, CRX
//! wavelet decoder with true reduced-resolution decoding, the fixed sample linearisation, and a small
//! "develop to preview" path. See README.md for the design, the limits and the licence (LGPL 2.1).
//!
//! `unsafe` is denied in the library with one exception: `internal::cpu` calls the AVX2 builds of
//! the hot loops after a run-time check (README, "Unsafe code"). Test builds add one counting
//! allocator, which is how the ported allocation test measures what the C# reads from the garbage
//! collector.

#![deny(unsafe_code)]

mod cancellation;
mod crm_file;
mod crx_decoder;
mod crx_linearization;
mod crx_preview;
mod crx_reduced_scale_correction;
mod crx_types;
mod internal;

#[cfg(test)]
mod tests;

pub use cancellation::CancellationToken;
pub use crm_file::{CrmFile, CrmFrameEntry, CrmVideoInfo};
pub use crx_decoder::CrxDecoder;
pub use crx_linearization::CrxLinearization;
pub use crx_preview::{CrxPreview, CrxPreviewOptions};
pub use crx_reduced_scale_correction::CrxReducedScaleCorrection;
pub use crx_types::{CrxCfaLayout, CrxError, CrxRect, CrxScale, CrxSize, CrxStreamInfo};
