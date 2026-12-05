//! Port of src/DoubleFish.Core/Projection/ScaleFilterColorMatrix.cs.
//!
//! FFmpeg's `scale` filter spells YCbCr matrices its own way (`in_color_matrix=bt2020`), not the
//! way ffprobe reports a clip's tag ("bt2020nc").

use crate::support::dotnet_text;

/// The matrix taken for a clip that carries no matrix tag.
pub(crate) const ASSUMED_FOR_UNTAGGED_CLIPS: &str = "bt709";

/// The scale filter's name for a clip's matrix tag, or `None` when it has no name for it.
pub(crate) fn from_tag(color_matrix_tag: Option<&str>) -> Option<&'static str> {
    match color_matrix_tag {
        Some("bt709") => Some("bt709"),
        Some("smpte170m") => Some("smpte170m"),
        Some("bt470bg") => Some("bt470"),
        Some("fcc") => Some("fcc"),
        Some("smpte240m") => Some("smpte240m"),
        Some("bt2020nc") => Some("bt2020"),
        _ => None,
    }
}

/// The matrix to name when converting a clip to RGB: its own, [`ASSUMED_FOR_UNTAGGED_CLIPS`]
/// when it has no tag, or `None` when the tag has no name in the scale filter (FFmpeg then
/// follows the tag on the frames).
pub(crate) fn for_conversion_to_rgb(color_matrix_tag: Option<&str>) -> Option<&'static str> {
    if dotnet_text::is_null_or_white_space(color_matrix_tag) {
        Some(ASSUMED_FOR_UNTAGGED_CLIPS)
    } else {
        from_tag(color_matrix_tag)
    }
}
