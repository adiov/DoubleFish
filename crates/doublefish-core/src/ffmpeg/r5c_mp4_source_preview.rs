//! Port of src/DoubleFish.Core/FFmpeg/R5CMp4SourcePreview.cs.

use rayon::prelude::*;

use super::precise_decode_command;
use super::precise_frame_window::PreciseFrameWindow;
use super::{throw_if_cancellation_requested, Result};
use crate::api::{ColorTransform, ColorTransformKind, FactoryLensModel, MediaInfo};
use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::imaging::png_encoder;
use crate::support::dotnet_math;
use crate::CancellationToken;

const SAMPLE_SCALE: i32 = 256;

/// `PngEncoder.BytesPerPixel` as a length.
const BYTES_PER_PIXEL: usize = png_encoder::BYTES_PER_PIXEL as usize;

/// `sizeof(ushort)`.
const WORD_BYTES: usize = 2;

/// Develops the source-view picture before reducing it to the preview size.
pub(crate) struct R5CMp4SourcePreview {
    source: MediaInfo,
    converter: R5CMp4RgbConverter,
    view_assist: Option<&'static R5CMp4ViewAssist>,
    planar_rgb: Vec<u8>,
    columns: Option<Vec<Sample>>,
    rows: Option<Vec<Sample>>,
    /// `ParallelOptions.CancellationToken` in the C#.
    cancellation_token: CancellationToken,
    width: i32,
    height: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sample {
    first: i32,
    second: i32,
    weight: i32,
}

impl R5CMp4SourcePreview {
    fn new(
        source: &MediaInfo,
        converter: R5CMp4RgbConverter,
        view_assist: Option<&'static R5CMp4ViewAssist>,
        max_width_pixels: i32,
        cancellation_token: &CancellationToken,
    ) -> R5CMp4SourcePreview {
        let planar_rgb = vec![0_u8; converter.destination_frame_bytes()];
        let (width, height) = get_size(source, max_width_pixels);
        let (columns, rows) = if width != source.width || height != source.height {
            (Some(build_samples(source.width, width)), Some(build_samples(source.height, height)))
        } else {
            (None, None)
        };
        R5CMp4SourcePreview {
            source: source.clone(),
            converter,
            view_assist,
            planar_rgb,
            columns,
            rows,
            cancellation_token: cancellation_token.clone(),
            width,
            height,
        }
    }

    pub(crate) fn width(&self) -> i32 {
        self.width
    }

    pub(crate) fn height(&self) -> i32 {
        self.height
    }

    /// The clip this picture is of (the C# field `source`).
    pub(crate) fn source(&self) -> &MediaInfo {
        &self.source
    }

    /// `SourceFrameBytes` (an `int` in the C#).
    pub(crate) fn source_frame_bytes(&self) -> usize {
        self.converter.source_frame_bytes()
    }

    pub(crate) fn try_create(
        source: &MediaInfo,
        lens: Option<&FactoryLensModel>,
        color: Option<&ColorTransform>,
        max_width_pixels: i32,
        cancellation_token: &CancellationToken,
    ) -> Option<R5CMp4SourcePreview> {
        let (converter, view_assist) = try_create_converter(source, lens, color, cancellation_token);
        converter.map(|converter| R5CMp4SourcePreview::new(source, converter, view_assist, max_width_pixels, cancellation_token))
    }

    /// The instance overload of `BuildDecodeArguments`.
    pub(crate) fn build_decode_arguments(&self, window: &PreciseFrameWindow, target: &str) -> Result<Vec<String>> {
        build_decode_arguments(&self.source, window, target)
    }

    /// Turns one decoded frame into the rows of the preview (packed R, G, B).
    pub(crate) fn convert(&mut self, decoded_yuv: &[u8], rgb_rows: &mut [u8]) -> Result<()> {
        self.converter.convert(decoded_yuv, &mut self.planar_rgb)?;
        if let Some(view_assist) = self.view_assist {
            view_assist.apply_in_place(&mut self.planar_rgb, self.source.width, self.source.height, &self.cancellation_token, false)?;
        }

        let (Some(columns), Some(rows)) = (self.columns.as_deref(), self.rows.as_deref()) else {
            return pack_rgb24(&self.planar_rgb, rgb_rows, self.width, self.height, &self.cancellation_token);
        };

        // `Parallel.For` with a cancelled token starts no row.
        throw_if_cancellation_requested(&self.cancellation_token)?;
        let source_width = self.source.width as usize;
        let plane_size = source_width * self.source.height as usize;
        let width = self.width as usize;
        let planes = self.planar_rgb.as_slice();
        // `rgbRows.Span.Slice(y * Width * 3, Width * 3)` for every row: the buffer must hold them all.
        let output_rows = &mut rgb_rows[..self.height as usize * width * BYTES_PER_PIXEL];
        output_rows.par_chunks_mut(width * BYTES_PER_PIXEL).enumerate().for_each(|(y, output)| {
            let vertical = rows[y];
            let top = vertical.first as usize * source_width;
            let bottom = vertical.second as usize * source_width;
            for (x, pixel) in output.chunks_exact_mut(BYTES_PER_PIXEL).enumerate() {
                let horizontal = columns[x];
                pixel[0] = interpolate(planes, 2 * plane_size, top, bottom, horizontal, vertical.weight);
                pixel[1] = interpolate(planes, 0, top, bottom, horizontal, vertical.weight);
                pixel[2] = interpolate(planes, plane_size, top, bottom, horizontal, vertical.weight);
            }
        });
        // A token cancelled meanwhile ends the C# loop with the same exception.
        throw_if_cancellation_requested(&self.cancellation_token)
    }
}

/// The converter of a supported R5 C clip and, with a display assist selected, its response
/// (`out viewAssist` in the C#). No converter when the clip or the colour is not supported.
pub(crate) fn try_create_converter(
    source: &MediaInfo,
    lens: Option<&FactoryLensModel>,
    color: Option<&ColorTransform>,
    cancellation_token: &CancellationToken,
) -> (Option<R5CMp4RgbConverter>, Option<&'static R5CMp4ViewAssist>) {
    if !source.frame_rate.is_valid() || !source.is_r5c_dual_fisheye_mp4(lens) {
        return (None, None);
    }

    if let Some(color) = color.filter(|color| color.kind != ColorTransformKind::None) {
        let view_assist = R5CMp4ViewAssist::try_create(source, Some(color));
        return (view_assist.and_then(|assist| assist.create_converter(source, cancellation_token)), view_assist);
    }

    let supported = (source.video_codec == "h264" && matches!(source.width, 3840 | 4096) && source.height == 2160)
        || (source.video_codec == "hevc" && source.has_standard_r5c_mp4_dimensions());
    let converter = if supported {
        R5CMp4RgbConverter::try_create(source, &ColorTransform::none(), cancellation_token, true, true, false)
    } else {
        None
    };
    (converter, None)
}

pub(crate) fn get_size(source: &MediaInfo, max_width_pixels: i32) -> (i32, i32) {
    let width = source.width.min(max_width_pixels);
    // MidpointRounding.AwayFromZero.
    let height = 2_i32.wrapping_mul(1.max((f64::from(width) * f64::from(source.height) / f64::from(source.width) / 2.0).round() as i32));
    (width, height)
}

/// The static overload of `BuildDecodeArguments`.
pub(crate) fn build_decode_arguments(source: &MediaInfo, window: &PreciseFrameWindow, target: &str) -> Result<Vec<String>> {
    let timing =
        precise_decode_command::build_constant_rate_filter(source.frame_rate, window.seek_is_half_a_frame_early(), window.slot_grid_offset);
    precise_decode_command::build(source, window.decoder_seek, None, &timing, window.frame_count, &source.pixel_format, target, false)
}

/// Packs planar 16-bit G, B, R into rows of 8-bit R, G, B (the high bytes). The C# takes a
/// `ParallelOptions`, of which only the cancellation token matters here.
pub(crate) fn pack_rgb24(planar: &[u8], packed: &mut [u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    let width = width as usize;
    let height = height as usize;
    let plane_size = width * height;
    let row_bytes = width * BYTES_PER_PIXEL;
    if row_bytes == 0 {
        return Ok(());
    }

    packed[..height * row_bytes].par_chunks_mut(row_bytes).enumerate().for_each(|(row, output)| {
        let offset = row * width;
        let red = &planar[(2 * plane_size + offset) * WORD_BYTES..][..width * WORD_BYTES];
        let green = &planar[offset * WORD_BYTES..][..width * WORD_BYTES];
        let blue = &planar[(plane_size + offset) * WORD_BYTES..][..width * WORD_BYTES];
        for (x, pixel) in output.chunks_exact_mut(BYTES_PER_PIXEL).enumerate() {
            // The high byte of a little-endian word.
            pixel[0] = red[x * WORD_BYTES + 1];
            pixel[1] = green[x * WORD_BYTES + 1];
            pixel[2] = blue[x * WORD_BYTES + 1];
        }
    });
    throw_if_cancellation_requested(cancellation_token)
}

/// `plane` is the index of the plane's first word in `planes`.
fn interpolate(planes: &[u8], plane: usize, top: usize, bottom: usize, horizontal: Sample, vertical_weight: i32) -> u8 {
    // `plane[index] >> 8`: the high byte of a little-endian word.
    let high = |index: usize| i32::from(planes[(plane + index) * WORD_BYTES + 1]);
    let left = horizontal.first as usize;
    let right = horizontal.second as usize;
    let right_weight = horizontal.weight;
    let left_weight = SAMPLE_SCALE - right_weight;
    let upper = high(top + left) * left_weight + high(top + right) * right_weight;
    let lower = high(bottom + left) * left_weight + high(bottom + right) * right_weight;
    const AREA_SCALE: i32 = SAMPLE_SCALE * SAMPLE_SCALE;
    ((upper * (SAMPLE_SCALE - vertical_weight) + lower * vertical_weight + AREA_SCALE / 2) / AREA_SCALE) as u8
}

fn build_samples(full_size: i32, preview_size: i32) -> Vec<Sample> {
    (0..preview_size)
        .map(|index| {
            let center = dotnet_math::clamp(
                (f64::from(index) + 0.5) * f64::from(full_size) / f64::from(preview_size) - 0.5,
                0.0,
                f64::from(full_size - 1),
            );
            let first = center as i32;
            Sample {
                first,
                second: (first + 1).min(full_size - 1),
                weight: ((center - f64::from(first)) * f64::from(SAMPLE_SCALE)).round_ties_even() as i32,
            }
        })
        .collect()
}
