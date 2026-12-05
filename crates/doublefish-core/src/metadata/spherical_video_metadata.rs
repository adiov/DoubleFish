//! Port of src/DoubleFish.Core/Metadata/SphericalVideoMetadata.cs.

use super::spherical_video_boxes;
use crate::api::VideoOutputLayout;

/// How the two eyes are packed into one frame, as stored in the `st3d` box of the Spherical Video
/// V2 specification. The numeric values are the ones written to the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StereoLayout {
    /// One picture for both eyes.
    Monoscopic = 0,

    /// Left eye in the top half of the frame, right eye in the bottom half.
    TopBottom = 1,

    /// Left eye in the left half of the frame, right eye in the right half. This is what
    /// DoubleFish writes.
    LeftRight = 2,
}

/// What the Spherical Video V2 boxes in the first video track of a file say. Produced by
/// `vr180_metadata_reader`; used by tests and by the command-line "inspect" command.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SphericalVideoMetadata {
    /// Four character code of the video sample entry the boxes were looked for in, e.g. "avc1",
    /// "hvc1", "apch". (`required` in the C#.)
    pub sample_entry_type: String,

    /// Raw stereo mode byte of the `st3d` box, or `None` when the file has no such box. See
    /// [`Self::stereo`] for the known values 0 to 2.
    pub stereo_mode_code: Option<i32>,

    /// True when the file has an `sv3d` box.
    pub has_spherical_box: bool,

    /// Name of the tool that wrote the metadata (`svhd` box), or `None`.
    pub metadata_source: Option<String>,

    /// Type of the projection box inside `sv3d/proj`: "equi" (equirectangular), "cbmp" (cube
    /// map), "mshp" (mesh), or `None` when absent.
    pub projection_type: Option<String>,

    /// Pose yaw from `prhd`, degrees (stored as 16.16 fixed point).
    pub pose_yaw_degrees: f64,

    /// Pose pitch from `prhd`, degrees.
    pub pose_pitch_degrees: f64,

    /// Pose roll from `prhd`, degrees.
    pub pose_roll_degrees: f64,

    /// Equirectangular bounds from `equi`: the fraction (0 to 1) of the FULL 360 x 180 degree
    /// equirectangular picture that is missing on each side of the stored picture. `None` when
    /// there is no `equi` box.
    pub bounds_top_fraction: Option<f64>,

    /// See [`Self::bounds_top_fraction`].
    pub bounds_bottom_fraction: Option<f64>,

    /// See [`Self::bounds_top_fraction`].
    pub bounds_left_fraction: Option<f64>,

    /// See [`Self::bounds_top_fraction`].
    pub bounds_right_fraction: Option<f64>,
}

impl SphericalVideoMetadata {
    /// Stereo layout for the known mode codes, otherwise `None`.
    pub fn stereo(&self) -> Option<StereoLayout> {
        match self.stereo_mode_code {
            Some(0) => Some(StereoLayout::Monoscopic),
            Some(1) => Some(StereoLayout::TopBottom),
            Some(2) => Some(StereoLayout::LeftRight),
            _ => None,
        }
    }

    /// The video layout when stereo mode and equirectangular bounds describe one of the supported
    /// VR layouts.
    pub fn detected_layout(&self) -> Option<VideoOutputLayout> {
        if self.projection_type.as_deref() != Some(spherical_video_boxes::EQUIRECTANGULAR_BOX_TYPE)
            || self.bounds_top_fraction != Some(0.0)
            || self.bounds_bottom_fraction != Some(0.0)
        {
            return None;
        }

        let packing = if self.stereo_mode_code.is_none() { Some(StereoLayout::Monoscopic) } else { self.stereo() };
        let bounds_are = |fraction: f64| self.bounds_left_fraction == Some(fraction) && self.bounds_right_fraction == Some(fraction);
        match packing {
            Some(StereoLayout::LeftRight) if bounds_are(0.25) => Some(VideoOutputLayout::Stereo180),
            Some(StereoLayout::TopBottom) if bounds_are(0.0) => Some(VideoOutputLayout::Stereo360),
            Some(StereoLayout::Monoscopic) if bounds_are(0.25) => Some(VideoOutputLayout::Mono180),
            Some(StereoLayout::Monoscopic) if bounds_are(0.0) => Some(VideoOutputLayout::Mono360),
            _ => None,
        }
    }

    /// True when the metadata describes a left-right, 180-degree equirectangular video.
    pub fn is_vr180_side_by_side(&self) -> bool {
        self.detected_layout() == Some(VideoOutputLayout::Stereo180)
    }
}
