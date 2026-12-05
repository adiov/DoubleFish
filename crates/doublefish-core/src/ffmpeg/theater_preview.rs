//! Port of src/DoubleFish.Core/FFmpeg/TheaterPreview.cs.

use super::{Error, Result};
use crate::api::{ConversionSettings, MediaInfo, ProjectionMode, TheaterCrop, VideoOutputLayout};
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::remap::{theater_lens_settings, TheaterGeometry};

/// The layout and crop of a Theater preview.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TheaterPreview {
    pub(crate) layout: VideoOutputLayout,
    pub(crate) crop: TheaterCrop,
}

impl TheaterPreview {
    pub(crate) fn new(layout: VideoOutputLayout, crop: TheaterCrop) -> TheaterPreview {
        TheaterPreview { layout, crop }
    }

    pub(crate) fn mono(&self) -> bool {
        self.layout == VideoOutputLayout::MonoTheater
    }

    pub(crate) fn prepare(&self, source: &MediaInfo, settings: &ConversionSettings) -> Result<ConversionSettings> {
        // `!Enum.IsDefined(Crop)` in the C#: a Rust enum holds no undefined value.
        if !self.layout.is_theater() {
            return Err(Error::argument("Choose a Theater preview layout and crop.", ""));
        }
        if settings.is_single_fisheye && !self.mono() {
            return Err(Error::argument("A single-fisheye source requires a 2D Theater preview.", ""));
        }

        Ok(ConversionSettings { projection: ProjectionMode::Precise, ..theater_lens_settings::prepare(source, settings) })
    }

    /// # Panics
    /// When the settings have no lens model (the C# dereferences it: `NullReferenceException`).
    pub(crate) fn get_geometry(&self, settings: &ConversionSettings, max_width_pixels: i32) -> Result<TheaterGeometry> {
        let eye_width = filter_graph_builder::get_output_eye_size_pixels(
            &ConversionSettings { is_single_fisheye: self.mono(), ..settings.clone() },
            FilterGraphPurpose::preview(max_width_pixels)?,
        );
        let (_, eye_height) = self.layout.get_dimensions(eye_width, self.crop);
        let lens_model = settings.lens_model.as_ref().expect("a Theater preview needs a lens model");
        Ok(TheaterGeometry::new(eye_width, eye_height, self.crop == TheaterCrop::Uncropped, &lens_model.lens_name))
    }
}

pub(crate) fn decode_eye_size(geometry: &TheaterGeometry) -> i32 {
    2_i32.wrapping_mul(geometry.width().max(geometry.height()))
}
