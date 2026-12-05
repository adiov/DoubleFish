//! Port of src/DoubleFish.Core/Projection/FilterGraphPurpose.cs.

use super::{Error, Result};

/// What a filter graph is built for: the export at full size, or a preview that must fit a
/// maximum frame width. Moving headset previews can request a cheaper sampling kernel
/// while using the same eye geometry, masks and color processing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FilterGraphPurpose {
    preview_max_width_pixels: Option<i32>,
    pub(crate) v360_interpolation: &'static str,
}

impl FilterGraphPurpose {
    /// The export: pictures at the size the settings ask for.
    pub(crate) const EXPORT: FilterGraphPurpose = FilterGraphPurpose { preview_max_width_pixels: None, v360_interpolation: "lanczos" };

    /// A preview whose whole frame is at most `max_width_pixels` wide (at least 2).
    pub(crate) fn preview(max_width_pixels: i32) -> Result<FilterGraphPurpose> {
        Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;
        Ok(FilterGraphPurpose { preview_max_width_pixels: Some(max_width_pixels), v360_interpolation: "lanczos" })
    }

    pub(crate) fn headset_playback(max_width_pixels: i32) -> Result<Self> {
        Ok(Self { v360_interpolation: "linear", ..Self::preview(max_width_pixels)? })
    }

    /// The widest allowed preview frame, or `None` for an export.
    pub(crate) fn preview_max_width_pixels(&self) -> Option<i32> {
        self.preview_max_width_pixels
    }
}
