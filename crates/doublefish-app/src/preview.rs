//! The paused preview: `MainWindow.RenderPreviewAsync` split in two. `build_request` runs on the
//! UI thread and captures everything the frame depends on; `render` runs on a worker thread and
//! calls the engine. Managed renderers return RGB24 directly, while FFmpeg filters return PNG.

use doublefish_core::api::{
    CinemaRawPreviewScale, ColorTransform, ConversionSettings, FactoryLensModel, MediaInfo, ProjectionMode, TheaterCrop,
    VideoOutputLayout,
};
use doublefish_core::ffmpeg::still_image_exporter::{self, StillImageLayout};
use doublefish_core::ffmpeg::{cinema_raw_playback::CinemaRawPlayback, preview_renderer};
use doublefish_core::{CancellationToken, TimeSpan};

use crate::export_panel::ExportPanelState;
use crate::session::{ClipSession, ColourModel, PreviewView};

/// A failure to show: the message for the status line and, for an FFmpeg failure, its output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppError {
    pub message: String,
    pub details: Option<String>,
    pub cancelled: bool,
}

impl AppError {
    pub fn message(message: impl Into<String>) -> AppError {
        AppError { message: message.into(), details: None, cancelled: false }
    }
}

impl From<doublefish_core::ffmpeg::Error> for AppError {
    fn from(error: doublefish_core::ffmpeg::Error) -> AppError {
        AppError {
            message: error.to_string(),
            details: error.as_ffmpeg_failed().map(|(_, _, output)| output.to_owned()),
            cancelled: error.is_cancelled(),
        }
    }
}

impl From<String> for AppError {
    fn from(message: String) -> AppError {
        AppError::message(message)
    }
}

/// An RGB24 picture, top row first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Upload-ready pixels. Cloning the image for the texture shares its storage.
pub type DisplayPicture = std::sync::Arc<eframe::egui::ColorImage>;

impl Picture {
    pub fn display(&self) -> DisplayPicture {
        eframe::egui::ColorImage::from_rgb([self.width, self.height], &self.rgb).into()
    }

    pub fn from_display(image: &eframe::egui::ColorImage) -> Self {
        let rgb = image.pixels.iter().flat_map(|pixel| [pixel.r(), pixel.g(), pixel.b()]).collect();
        Self { width: image.width(), height: image.height(), rgb }
    }
}

/// Decodes a PNG (8 or 16 bits, grey/RGB with or without alpha, or palette) to RGB24.
pub fn decode_png(bytes: &[u8]) -> Result<Picture, String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|error| format!("The preview picture could not be read. {error}"))?;
    let size = reader.output_buffer_size().ok_or("The preview picture is too large.")?;
    let mut buffer = vec![0_u8; size];
    let info = reader.next_frame(&mut buffer).map_err(|error| format!("The preview picture could not be read. {error}"))?;
    let (width, height) = (info.width as usize, info.height as usize);
    buffer.truncate(info.buffer_size());
    let rgb = match info.color_type {
        png::ColorType::Rgb => buffer,
        png::ColorType::Rgba => buffer.chunks_exact(4).flat_map(|pixel| [pixel[0], pixel[1], pixel[2]]).collect(),
        png::ColorType::Grayscale => buffer.iter().flat_map(|&grey| [grey, grey, grey]).collect(),
        png::ColorType::GrayscaleAlpha => buffer.chunks_exact(2).flat_map(|pixel| [pixel[0], pixel[0], pixel[0]]).collect(),
        png::ColorType::Indexed => return Err("The preview picture has an unexpected pixel format.".to_owned()),
    };
    if rgb.len() != width * height * 3 {
        return Err("The preview picture has an unexpected size.".to_owned());
    }
    Ok(Picture { width, height, rgb })
}

/// One paused frame to render.
#[derive(Clone, Debug)]
pub enum PreviewRequest {
    Projected { media: MediaInfo, settings: Box<ConversionSettings>, time: TimeSpan, width: i32 },
    Source {
        media: MediaInfo,
        time: TimeSpan,
        width: i32,
        lens: Option<Box<FactoryLensModel>>,
        color: ColorTransform,
        native_fisheye: bool,
    },
    Theater {
        media: MediaInfo,
        settings: Box<ConversionSettings>,
        time: TimeSpan,
        width: i32,
        layout: VideoOutputLayout,
        crop: TheaterCrop,
    },
    StillTheater {
        media: MediaInfo,
        settings: Box<ConversionSettings>,
        width: i32,
        layout: StillImageLayout,
        mono_crop: TheaterCrop,
    },
    Raw {
        media: MediaInfo,
        settings: Box<ConversionSettings>,
        time: TimeSpan,
        width: i32,
        show_source: bool,
        native_fisheye: bool,
        native_full: bool,
        wants_native_quarter: bool,
        theater: Option<(VideoOutputLayout, TheaterCrop)>,
        scale: CinemaRawPreviewScale,
        optical_lens: Option<Box<FactoryLensModel>>,
    },
}

impl PreviewRequest {
    /// Only a projected hemisphere can be sampled by the look-around viewer.
    pub fn is_spherical(&self) -> bool {
        matches!(self, Self::Projected { .. } | Self::Raw { show_source: false, theater: None, .. })
    }
}

/// `ReadSourcePreviewColor`.
pub fn source_preview_color(session: &ClipSession, colour: &ColourModel) -> Result<ColorTransform, String> {
    if session.clip.media.is_r5c_dual_fisheye_mp4(session.clip.camera_attitude_source()) {
        colour.read(false, Some(&session.clip))
    } else {
        Ok(ColorTransform::none())
    }
}

/// Captures the state the paused frame depends on (the first half of `RenderPreviewAsync`).
pub fn build_request(
    session: &ClipSession,
    colour: &ColourModel,
    export: &ExportPanelState,
    view: &PreviewView,
) -> Result<PreviewRequest, String> {
    let media = session.clip.media.clone();
    let show_source = view.show_source;
    let theater = session.video_theater_preview(view, export);
    let native_fisheye = session.use_native_fisheye_preview(view, export);
    let time = session.preview_time();
    let width = session.preview_width(view, export);

    if session.clip.is_cinema_raw {
        let settings = session.read_settings(false, colour, export, view)?;
        let scale = view.processing_scale(&settings);
        let native_view = if show_source { native_fisheye } else { settings.projection == ProjectionMode::Precise };
        let native_full = !theater
            && native_view
            && session.native_preview_width(view, export) == Some(8192)
            && scale == CinemaRawPreviewScale::Full
            && media.width == 8192
            && media.height == 4320
            && media.bit_depth == 12
            && media.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
            && settings.raw_development.as_ref().is_some_and(|raw| !raw.quick_development);
        // `WantsNativeQuarterPreview`: the projected view at the fixed 2048 px width, processed at Quarter scale.
        let wants_native_quarter = !theater
            && !show_source
            && width == CinemaRawPlayback::FIXED_QUARTER_PROJECTION_WIDTH
            && scale == CinemaRawPreviewScale::Quarter;
        return Ok(PreviewRequest::Raw {
            media,
            settings: Box::new(settings),
            time,
            width,
            show_source,
            native_fisheye,
            native_full,
            wants_native_quarter,
            theater: theater.then_some((export.video_layout, export.video_crop)),
            scale,
            optical_lens: session.raw_optical_lens().cloned().map(Box::new),
        });
    }

    if !show_source && media.is_still_image && export.preview_layout() != StillImageLayout::Stereo180 {
        return Ok(PreviewRequest::StillTheater {
            media,
            settings: Box::new(session.read_settings(false, colour, export, view)?),
            width,
            layout: export.preview_layout(),
            mono_crop: export.still_mono_crop,
        });
    }
    if theater {
        return Ok(PreviewRequest::Theater {
            media,
            settings: Box::new(session.read_settings(false, colour, export, view)?),
            time,
            width,
            layout: export.video_layout,
            crop: export.video_crop,
        });
    }
    if show_source {
        return Ok(PreviewRequest::Source {
            media,
            time,
            width,
            lens: session.clip.camera_attitude_source().cloned().map(Box::new),
            color: source_preview_color(session, colour)?,
            native_fisheye,
        });
    }
    Ok(PreviewRequest::Projected {
        media,
        settings: Box::new(session.read_settings(false, colour, export, view)?),
        time,
        width,
    })
}

/// Renders the frame (the engine half of `RenderPreviewAsync`). Blocking; for a worker thread.
pub fn render(
    request: &PreviewRequest,
    cancellation: &CancellationToken,
    cache: Option<&preview_renderer::PreviewFrameCache>,
) -> Result<Picture, AppError> {
    use preview_renderer::{PreviewFrame, RawPreviewView};
    let frame = match request {
        PreviewRequest::Projected { media, settings, time, width } => {
            preview_renderer::render_preview_with_cache(media, settings, *time, *width, None, cancellation, cache)?
        }
        PreviewRequest::Source { media, time, width, lens, color, native_fisheye } => {
            preview_renderer::render_source_preview(media, *time, *width, lens.as_deref(), cancellation, Some(color), *native_fisheye)?
        }
        PreviewRequest::Theater { media, settings, time, width, layout, crop } => {
            preview_renderer::render_preview_with_cache(media, settings, *time, *width, Some((*layout, *crop)), cancellation, cache)?
        }
        PreviewRequest::StillTheater { media, settings, width, layout, mono_crop } => {
            still_image_exporter::render_theater_preview_rgb(media, settings, *width, *layout, *mono_crop, cancellation)?.into()
        }
        PreviewRequest::Raw { media, settings, time, width, native_full: true, native_fisheye, optical_lens, .. } => {
            preview_renderer::render_native_raw_paused_rgb24(
                media, settings, *time, *width, *native_fisheye, optical_lens.as_deref(), cancellation,
            )?.into()
        }
        PreviewRequest::Raw {
            media,
            settings,
            time,
            width,
            show_source,
            native_fisheye,
            native_full: false,
            wants_native_quarter,
            theater,
            scale,
            optical_lens,
        } => {
            let lens = optical_lens.as_deref();
            let view = if let Some((layout, crop)) = theater {
                RawPreviewView::Theater(*layout, *crop)
            } else if *wants_native_quarter
                && CinemaRawPlayback::can_open_fixed_quarter_projection(media, settings, lens, cancellation)?
            {
                RawPreviewView::FixedQuarter
            } else if *native_fisheye {
                RawPreviewView::NativeFisheye
            } else if *show_source {
                RawPreviewView::Source
            } else {
                RawPreviewView::Projected
            };
            preview_renderer::render_raw_preview(media, settings, *time, *width, view, *scale, lens, cancellation)?
        }
    };
    if cancellation.is_cancellation_requested() {
        return Err(AppError { message: "The operation was canceled.".to_owned(), details: None, cancelled: true });
    }
    match frame {
        PreviewFrame::Rgb24 { width, height, rows } => Ok(Picture { width: width as usize, height: height as usize, rgb: rows }),
        PreviewFrame::Png(png) => decode_png(&png).map_err(AppError::message),
    }
}

/// The engine's PNG for a request that produces one (the smoke run writes it to a file).
pub fn render_png(request: &PreviewRequest, cancellation: &CancellationToken) -> Result<Vec<u8>, AppError> {
    match request {
        PreviewRequest::Projected { media, settings, time, width } => {
            Ok(preview_renderer::render_frame(media, settings, *time, *width, cancellation)?)
        }
        PreviewRequest::Source { media, time, width, lens, color, native_fisheye } => Ok(
            preview_renderer::render_source_frame_with_lens(media, *time, *width, lens.as_deref(), cancellation, Some(color), *native_fisheye)?,
        ),
        other => {
            let picture = render(other, cancellation, None)?;
            encode_png(&picture).map_err(AppError::message)
        }
    }
}

/// Writes an RGB24 picture as a PNG.
pub fn encode_png(picture: &Picture) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, picture.width as u32, picture.height as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
        writer.write_image_data(&picture.rgb).map_err(|error| error.to_string())?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(color: png::ColorType, depth: png::BitDepth, width: u32, height: u32, data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, width, height);
            encoder.set_color(color);
            encoder.set_depth(depth);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(data).unwrap();
        }
        bytes
    }

    #[test]
    fn decodes_rgb_rgba_grey_and_sixteen_bit() {
        let rgb = encode(png::ColorType::Rgb, png::BitDepth::Eight, 2, 1, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(decode_png(&rgb).unwrap(), Picture { width: 2, height: 1, rgb: vec![1, 2, 3, 4, 5, 6] });
        let rgba = encode(png::ColorType::Rgba, png::BitDepth::Eight, 1, 2, &[1, 2, 3, 255, 4, 5, 6, 0]);
        assert_eq!(decode_png(&rgba).unwrap(), Picture { width: 1, height: 2, rgb: vec![1, 2, 3, 4, 5, 6] });
        let grey = encode(png::ColorType::Grayscale, png::BitDepth::Eight, 2, 1, &[7, 9]);
        assert_eq!(decode_png(&grey).unwrap().rgb, [7, 7, 7, 9, 9, 9]);
        let deep = encode(png::ColorType::Rgb, png::BitDepth::Sixteen, 1, 1, &[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc]);
        assert_eq!(decode_png(&deep).unwrap().rgb, [0x12, 0x56, 0x9a]);
        assert!(decode_png(b"not a png").is_err());
    }
}
