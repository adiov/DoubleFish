//! Port of src/DoubleFish.Core/Corrections/StabilizationPath.cs.
//!
//! The C# type is in the namespace `DoubleFish.Core.Api` and `ConversionSettings.Stabilization`
//! carries it, so this file is compiled as part of the `api` module (see `api/mod.rs`) and is
//! there without the `corrections` feature; `corrections` re-exports it.

use std::sync::Arc;

use crate::api::{Error, Result, Rotation};

/// Per-frame viewing corrections for a contiguous range of frames in the source clip.
/// Frame zero refers to the first source image, even if a preview or export starts later.
///
/// The C# type is a class, so settings that carry it share one object. Here the rotations are
/// behind `Arc`: a clone is cheap, and two paths are equal when their contents are.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilizationPath {
    first_source_frame: i64,
    corrections: Arc<[Rotation]>,
    mask_corrections: Option<Arc<[Rotation]>>,
}

impl StabilizationPath {
    /// Copies an analysis result. Each rotation acts on the output ray before horizon levelling
    /// and the per-eye lens rotation.
    ///
    /// - `first_source_frame`: zero-based source frame corresponding to the first correction.
    /// - `corrections`: one picture rotation per source frame in display order.
    /// - `mask_corrections`: one lens-mask rotation per source frame, or `None` to keep the
    ///   configured mask fixed (the C# constructor with two parameters).
    pub fn new(
        first_source_frame: i64,
        corrections: &[Rotation],
        mask_corrections: Option<&[Rotation]>,
    ) -> Result<StabilizationPath> {
        if first_source_frame < 0 {
            return Err(Error::ArgumentOutOfRange {
                message: format!("firstSourceFrame ('{first_source_frame}') must be a non-negative value."),
                parameter_name: "firstSourceFrame",
            });
        }

        if corrections.is_empty() || first_source_frame > i64::MAX - (corrections.len() as i64 - 1) {
            return Err(Error::argument(
                "The analyzed source frame range must be nonempty and representable.",
                "corrections",
            ));
        }

        validate_rotations(corrections, "corrections")?;
        if let Some(masks) = mask_corrections {
            if masks.len() != corrections.len() {
                return Err(Error::argument(
                    "The lens-mask path must cover the same frames as the picture path.",
                    "maskCorrections",
                ));
            }

            validate_rotations(masks, "maskCorrections")?;
        }

        Ok(StabilizationPath {
            first_source_frame,
            corrections: corrections.into(),
            mask_corrections: mask_corrections.map(Into::into),
        })
    }

    /// The first source frame covered by this analysis.
    pub fn first_source_frame(&self) -> i64 {
        self.first_source_frame
    }

    /// The number of contiguous source frames covered by this analysis.
    pub fn frame_count(&self) -> i32 {
        self.corrections.len() as i32
    }

    /// The last source frame covered by this analysis.
    pub fn last_source_frame(&self) -> i64 {
        self.first_source_frame + i64::from(self.frame_count() - 1)
    }

    /// The rotation for the requested source frame. The caller must analyze the entire selected
    /// frame range before applying stabilization.
    pub fn get_correction(&self, source_frame: i64) -> Result<Rotation> {
        Ok(self.corrections[self.get_index(source_frame)?])
    }

    /// The independent mask rotation for an analyzed source frame, if supplied.
    pub fn get_mask_correction(&self, source_frame: i64) -> Result<Option<Rotation>> {
        let index = self.get_index(source_frame)?;
        Ok(self.mask_corrections.as_ref().map(|masks| masks[index]))
    }

    fn get_index(&self, source_frame: i64) -> Result<usize> {
        if source_frame < self.first_source_frame || source_frame > self.last_source_frame() {
            return Err(Error::ArgumentOutOfRange {
                message: "This source frame was not analyzed for stabilization.".to_string(),
                parameter_name: "sourceFrame",
            });
        }

        Ok((source_frame - self.first_source_frame) as usize)
    }
}

fn validate_rotations(rotations: &[Rotation], parameter_name: &'static str) -> Result<()> {
    for rotation in rotations {
        if !rotation.yaw_degrees.is_finite() || !rotation.pitch_degrees.is_finite() || !rotation.roll_degrees.is_finite() {
            return Err(Error::argument("Every source frame must have a finite rotation.", parameter_name));
        }
    }

    Ok(())
}
