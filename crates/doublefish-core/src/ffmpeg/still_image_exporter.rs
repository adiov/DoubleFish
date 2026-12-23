//! Port of src/DoubleFish.Core/FFmpeg/StillImageExporter.cs.
//!
//! The types are in the namespace `DoubleFish.Core.Api` in the C#.
//!
//! The C# methods return at once and work on thread-pool threads. Here every function blocks
//! until its work is done.

use super::precise_preview;
use super::{export_job_runner, ffmpeg_errors, ffmpeg_installation, jpeg_still_encoder, theater_still_renderer};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{
    self, ColorTransformKind, ConversionSettings, MediaInfo, ProjectionMode, SettingsProblem, TheaterCrop, TrimRange,
};
use crate::metadata::jpeg_still_metadata;
use crate::remap::theater_lens_settings;
use crate::support::{dotnet_path, dotnet_text};
use crate::CancellationToken;

/// The stereo packing and projection format of an exported photo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum StillImageLayout {
    /// Two square, side-by-side equirectangular half-spheres.
    #[default]
    Stereo180,
    /// Two centered, side-by-side rectilinear 16:9 eyes.
    Theater16x9,
    /// Two centered, side-by-side rectilinear 8:9 eyes.
    Theater8x9,
    /// Two side-by-side Theater eyes with the full circular view.
    TheaterUncropped,
    /// One equirectangular half-sphere from the first view.
    Mono180,
    /// One rectilinear view with its aspect ratio specified separately.
    MonoTheater,
}

/// A single dual-fisheye JPEG conversion and its output settings.
#[derive(Clone, Debug, PartialEq)]
pub struct StillImageExportRequest {
    /// The original still, from `media_probe::probe`.
    pub source: MediaInfo,
    /// The destination JPEG file.
    pub output_path: String,
    /// Projection, lens adjustments, colour and the size of one 180-degree eye.
    pub settings: ConversionSettings,
    /// JPEG quality from 1 through 10, highest at 10.
    pub image_quality: i32,
    /// Pack the two eyes top-to-bottom with black padding for the rear hemisphere.
    pub extend_to_360: bool,
    /// Whether an existing destination may be replaced.
    pub overwrite_existing_output: bool,
    /// Equirectangular or rectilinear Theater layout.
    pub layout: StillImageLayout,
    /// Aspect ratio or circular framing used by [`StillImageLayout::MonoTheater`].
    pub mono_theater_crop: TheaterCrop,
}

impl StillImageExportRequest {
    /// The record's constructor with its defaults: quality 10, no 360 padding, no overwriting,
    /// [`StillImageLayout::Stereo180`], [`TheaterCrop::Wide`].
    pub fn new(source: MediaInfo, output_path: impl Into<String>, settings: ConversionSettings) -> StillImageExportRequest {
        StillImageExportRequest {
            source,
            output_path: output_path.into(),
            settings,
            image_quality: 10,
            extend_to_360: false,
            overwrite_existing_output: false,
            layout: StillImageLayout::Stereo180,
            mono_theater_crop: TheaterCrop::Wide,
        }
    }

    pub(crate) fn frame_settings(&self) -> ConversionSettings {
        ConversionSettings {
            trim: TrimRange::WHOLE_CLIP,
            eye_match: self.settings.projected_eye_match(self.is_monoscopic()),
            ..self.settings.clone()
        }
    }

    pub(crate) fn is_theater(&self) -> bool {
        theater_still_renderer::is_theater(self.layout)
    }

    pub(crate) fn is_monoscopic(&self) -> bool {
        matches!(self.layout, StillImageLayout::Mono180 | StillImageLayout::MonoTheater)
    }

    pub(crate) fn uses_estimated_theater_lens(&self) -> bool {
        self.layout == StillImageLayout::MonoTheater && theater_lens_settings::uses_estimate(&self.settings)
    }

    /// Width and height of the JPEG.
    pub(crate) fn output_dimensions(&self) -> (i32, i32) {
        if self.is_theater() {
            theater_still_renderer::get_dimensions(self.settings.output_eye_size_pixels, self.layout, self.mono_theater_crop)
        } else {
            (
                if self.is_monoscopic() && !self.extend_to_360 {
                    self.settings.output_eye_size_pixels
                } else {
                    self.settings.output_width_pixels()
                },
                if self.extend_to_360 && !self.is_monoscopic() {
                    self.settings.output_width_pixels()
                } else {
                    self.settings.output_height_pixels()
                },
            )
        }
    }

    /// Checks the source, geometry and output settings for a still export.
    ///
    /// (The C# also reports a `Layout` or a `MonoTheaterCrop` that is no member of its enum; a
    /// Rust enum has no such values.)
    pub fn validate(&self) -> Vec<SettingsProblem> {
        let mut problems = Vec::new();
        if !self.source.is_still_image {
            problems.push(SettingsProblem::error("Source", "Choose a source still image."));
        } else if !dotnet_path::file_exists(&self.source.path) {
            problems.push(SettingsProblem::error("Source", format!("The source image was not found: {}", self.source.path)));
        }

        let frame_settings = self.frame_settings();
        let settings = if self.uses_estimated_theater_lens() && frame_settings.projection == ProjectionMode::Precise {
            ConversionSettings { projection: ProjectionMode::Fast, ..frame_settings }
        } else {
            frame_settings
        };
        problems.extend(settings.validate(Some(&self.source)).into_iter().map(|problem| problem.with_field_prefix("Settings.")));
        if !(1..=10).contains(&self.image_quality) {
            problems.push(SettingsProblem::error("ImageQuality", "JPEG quality must be between 1 and 10."));
        }

        if self.settings.is_single_fisheye && !self.is_monoscopic() {
            problems.push(SettingsProblem::error("Layout", "A single-fisheye photo requires a 2D layout."));
        }

        if self.is_monoscopic() && self.extend_to_360 && self.settings.output_eye_size_pixels % 4 != 0 {
            problems.push(SettingsProblem::error(
                "Settings.OutputEyeSizePixels",
                "360-degree padding requires an eye size divisible by four to align the chroma planes.",
            ));
        }

        if self.is_theater() && self.extend_to_360 {
            problems.push(SettingsProblem::error("ExtendTo360", "Only an equirectangular photo can extend to 360 degrees."));
        }

        if self.is_theater() && self.settings.projection != ProjectionMode::Precise && !self.uses_estimated_theater_lens() {
            problems.push(SettingsProblem::error("Layout", "Theater projection requires precise lens calibration."));
        }

        if dotnet_text::is_null_or_white_space(Some(&self.output_path)) {
            problems.push(SettingsProblem::error("OutputPath", "Choose where to save the converted image."));
            return problems;
        }

        let Ok(output) = dotnet_path::get_full_path(&self.output_path) else {
            problems.push(SettingsProblem::error("OutputPath", "Choose a valid file path for the JPEG image."));
            return problems;
        };

        let extension = dotnet_path::get_extension(&output);
        if !dotnet_text::equals_ordinal_ignore_case(extension, ".jpg") && !dotnet_text::equals_ordinal_ignore_case(extension, ".jpeg") {
            problems.push(SettingsProblem::error("OutputPath", "The output file must end in .jpg or .jpeg."));
        } else if dotnet_path::file_exists(&self.source.path)
            && dotnet_path::get_full_path(&self.source.path)
                .is_ok_and(|source_path| dotnet_text::equals_ordinal_ignore_case(&source_path, &output))
        {
            problems.push(SettingsProblem::error("OutputPath", "The output file must not be the source image itself."));
        } else if let Some(folder) = dotnet_path::get_directory_name(&output).filter(|folder| !dotnet_path::directory_exists(folder)) {
            problems.push(SettingsProblem::error("OutputPath", format!("The output folder does not exist: {folder}")));
        } else if dotnet_path::directory_exists(&output) {
            problems.push(SettingsProblem::error("OutputPath", "The output path is already a directory."));
        } else if !self.overwrite_existing_output && dotnet_path::file_exists(&output) {
            problems.push(SettingsProblem::error(
                "OutputPath",
                "The output file already exists. Confirm overwriting or choose another name.",
            ));
        }

        problems
    }
}

/// Renders the selected rectilinear layout as a sized PNG preview (the C# overload without a
/// crop: [`TheaterCrop::Wide`]).
pub fn render_theater_preview(
    source: &MediaInfo,
    settings: &ConversionSettings,
    max_width: i32,
    layout: StillImageLayout,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    render_theater_preview_with_crop(source, settings, max_width, layout, TheaterCrop::Wide, cancellation_token)
}

/// Renders a Theater preview with the requested monoscopic crop.
pub fn render_theater_preview_with_crop(
    source: &MediaInfo,
    settings: &ConversionSettings,
    max_width: i32,
    layout: StillImageLayout,
    mono_crop: TheaterCrop,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    let (width, height, rows) = render_theater_preview_rgb(source, settings, max_width, layout, mono_crop, cancellation_token)?;
    precise_preview::encode_png(width, height, &rows)
}

/// The same Theater preview, with the RGB24 raster ready for display.
pub fn render_theater_preview_rgb(
    source: &MediaInfo,
    settings: &ConversionSettings,
    max_width: i32,
    layout: StillImageLayout,
    mono_crop: TheaterCrop,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    if max_width < 2 {
        return Err(Error::argument_out_of_range(
            format!("maxWidth ('{max_width}') must be greater than or equal to '2'."),
            "maxWidth",
        ));
    }

    if !theater_still_renderer::is_theater(layout) {
        return Err(Error::argument_out_of_range("Specified argument was out of the range of valid values.", "layout"));
    }

    // `Task.Run(..., cancellationToken)` does not start the work for a token that is cancelled.
    throw_if_cancellation_requested(cancellation_token)?;

    let mut frame_settings = ConversionSettings { trim: TrimRange::WHOLE_CLIP, ..settings.clone() };
    if layout == StillImageLayout::MonoTheater && theater_lens_settings::uses_estimate(settings) {
        api::Error::throw_if_any_error(
            &ConversionSettings { projection: ProjectionMode::Fast, ..frame_settings.clone() }.validate(Some(source)),
        )?;
        frame_settings = theater_lens_settings::prepare(source, &frame_settings);
    }

    frame_settings.projection = ProjectionMode::Precise;
    api::Error::throw_if_any_error(&frame_settings.validate(Some(source)))?;
    let eye_width =
        frame_settings.output_eye_size_pixels.min(if layout == StillImageLayout::MonoTheater { max_width } else { max_width / 2 });
    let (width, height, mut rows) = theater_still_renderer::render(
        &ffmpeg_installation::locate()?,
        source,
        &frame_settings,
        eye_width,
        layout,
        mono_crop,
        cancellation_token,
    )?;
    if rows.is_empty() {
        return Err(ffmpeg_errors::failed("The source image did not contain a decodable frame.", 0, ""));
    }
    if let Some(correction) = settings.projected_eye_match(layout == StillImageLayout::MonoTheater) {
        correction.apply_stereo_rgb24(&mut rows, width as usize);
    }

    Ok((width, height, rows))
}

/// Writes a complete JPEG before moving it into place. Cancellation leaves any prior output intact.
pub fn run(request: &StillImageExportRequest, cancellation_token: &CancellationToken) -> Result<()> {
    // `Task.Run(..., cancellationToken)` does not start the work for a token that is cancelled.
    throw_if_cancellation_requested(cancellation_token)?;
    run_on_thread_pool(request, cancellation_token)
}

fn run_on_thread_pool(request: &StillImageExportRequest, cancellation_token: &CancellationToken) -> Result<()> {
    api::Error::throw_if_any_error(&request.validate())?;
    let tools = ffmpeg_installation::locate()?;
    let output = dotnet_path::get_full_path(&request.output_path).map_err(|message| Error::argument(message, "path"))?;
    let temporary = export_job_runner::create_temporary_output_path(&output);
    let _unfinished = export_job_runner::UnfinishedOutput::new(&temporary);
    let outcome = (|| -> Result<()> {
        let thumbnail = jpeg_still_encoder::encode(&tools, request, &temporary, cancellation_token)?;
        let (width, height) = request.output_dimensions();
        jpeg_still_metadata::write(
            &tools,
            &request.source.path,
            &temporary,
            width,
            height,
            request.settings.color.kind == ColorTransformKind::None,
            thumbnail.as_deref(),
            cancellation_token,
        )?;
        throw_if_cancellation_requested(cancellation_token)?;
        move_file(&temporary, &output, request.overwrite_existing_output)
    })();

    // Preserve the error that prevented the export from finishing; an external process can
    // lock the temporary file.
    let _ = std::fs::remove_file(&temporary);
    outcome
}

/// `File.Move(source, destination, overwrite)`.
fn move_file(source: &str, destination: &str, overwrite: bool) -> Result<()> {
    if !overwrite && dotnet_path::file_exists(destination) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "Cannot create a file when that file already exists.",
        )));
    }

    Ok(std::fs::rename(source, destination)?)
}
