//! Port of src/DoubleFish.Core/Remap/NativeFisheyePreview.cs.

use super::rgb24_preview_sampler::{self, Rgb24PreviewSample};
use super::{Error, Result};
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo};
use crate::calibration::factory_lens_defaults;
use crate::support::dotnet_math;
use crate::CancellationToken;

/// Places both physical fisheye halves in a stereo preview canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeFisheyePreview {
    source_width: i32,
    source_height: i32,
    width: i32,
    height: i32,
    source_columns: Vec<f32>,
    source_rows: Vec<f32>,
}

impl NativeFisheyePreview {
    /// Prepares the positions of a canvas `width` pixels wide and half as high.
    pub fn new(source_width: i32, source_height: i32, lens: &FactoryLensModel, width: i32) -> NativeFisheyePreview {
        let height = width / 2;
        let mut source_columns = vec![0.0_f32; width.max(0) as usize];
        let mut source_rows = vec![0.0_f32; height.max(0) as usize];

        // The verified R5 C recording sizes fit by height in a 2:1 canvas.
        let source_pixels_per_output_pixel = f64::from(source_height) / f64::from(height);
        let fitted_width = (f64::from(source_width) / source_pixels_per_output_pixel) as i32;
        let padding = (width - fitted_width) / 2;
        let fitted_midpoint = f64::from(fitted_width) * 0.5;
        let source_midpoint = f64::from(source_width) * 0.5;
        let pitch = lens.sensor_width_millimetres / f64::from(source_width);
        let design = factory_lens_defaults::rf_52mm_dual_fisheye();
        let design_center = design.circle_center_offset_millimetres / pitch;
        let design_radius = design.image_circle_diameter_millimetres * 0.5 / pitch;
        // When the leftmost design circle runs past the source edge, reduce the
        // displacement so the wrapped physical eye still fits the stereo canvas.
        let separation = design_center + dotnet_math::min(design_center, source_midpoint - design_radius);

        for (column, source_column) in source_columns.iter_mut().enumerate() {
            let canvas_x = f64::from(column as i32 - padding) - fitted_midpoint;
            let left = canvas_x < 0.0;
            let mut x = canvas_x * source_pixels_per_output_pixel + source_midpoint;
            x += if left { separation } else { -separation };
            let active =
                if left { x >= source_midpoint && x <= f64::from(source_width) } else { x >= 0.0 && x < source_midpoint };
            *source_column = if active { x as f32 } else { f32::NAN };
        }

        for (row, source_row) in source_rows.iter_mut().enumerate() {
            *source_row = (row as f64 * source_pixels_per_output_pixel) as f32;
        }

        NativeFisheyePreview { source_width, source_height, width, height, source_columns, source_rows }
    }

    /// Width of the canvas, in pixels.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Height of the canvas, in pixels.
    pub fn height(&self) -> i32 {
        self.height
    }

    /// The source position of every canvas column, in edge coordinates; not a number where the column is black.
    pub fn source_columns(&self) -> &[f32] {
        &self.source_columns
    }

    /// The source position of every canvas row.
    pub fn source_rows(&self) -> &[f32] {
        &self.source_rows
    }

    /// The preview for an R5 C dual fisheye MP4 of a standard size; `None` for any other source.
    pub fn try_create(source: &MediaInfo, lens: Option<&FactoryLensModel>, width: i32) -> Option<NativeFisheyePreview> {
        let lens = lens?;
        (source.has_standard_r5c_mp4_dimensions()
            && source.is_r5c_dual_fisheye_mp4(Some(lens))
            && source.frame_rate.is_valid()
            && lens.sensor_width_millimetres > 0.0)
            .then(|| NativeFisheyePreview::new(source.width, source.height, lens, width))
    }

    /// Whether a Cinema RAW source can be shown this way.
    pub fn supports_raw(source: &MediaInfo, lens: Option<&FactoryLensModel>) -> bool {
        source.width == 8192
            && source.height == 4320
            && source.bit_depth == 12
            && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
            && lens.is_some_and(|lens| lens.source == CalibrationSource::ClipMetadata && lens.sensor_width_millimetres > 0.0)
            && source.is_r5c_dual_fisheye(lens)
    }

    /// Renders the canvas (packed RGB24) from a packed RGB24 source frame.
    pub fn render(&self, source: &[u8], output: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        rgb24_preview_sampler::resample_separable(
            source,
            self.source_width,
            self.source_height,
            &self.source_columns,
            &self.source_rows,
            output,
            cancellation_token,
        )
    }

    /// The positions as a coordinate map, one sample per canvas pixel, row by row.
    pub fn build_coordinate_map(&self, cancellation_token: &CancellationToken) -> Result<Vec<Rgb24PreviewSample>> {
        let count = self.width.checked_mul(self.height).ok_or(Error::Overflow)?;
        let mut map = Vec::with_capacity(count.max(0) as usize);
        for y in &self.source_rows {
            if cancellation_token.is_cancellation_requested() {
                return Err(Error::OperationCanceled);
            }

            for x in &self.source_columns {
                map.push(Rgb24PreviewSample::new(*x, *y, if x.is_nan() { 0.0 } else { 1.0 }));
            }
        }

        Ok(map)
    }
}
