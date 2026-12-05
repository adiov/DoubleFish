//! Port of src/DoubleFish.Core/FFmpeg/PreciseFrameFormat.cs.
//!
//! The layout of the raw frames that travel between FFmpeg and our resampler in precise
//! projection: three full-size planes of 16-bit samples, either YCbCr or RGB.
//!
//! **Which of the two, and why.**
//!
//! - **No colour transform: YCbCr 4:4:4** (`yuv444p16le`). The clip's numbers are never converted
//!   to RGB and back, so no matrix and no range conversion can go wrong: a 10-bit code c arrives
//!   as c x 64 and leaves as c again (measured with FFmpeg 7.1.1 for both ranges; luma survives
//!   the round trip exactly). Only the colour planes are brought to full resolution for the remap
//!   and reduced again by the encoder's format, both times with the position of the colour
//!   samples named (`precise_decode_command::ASSUMED_CHROMA_LOCATION`), so colour does not shift
//!   against brightness at any output size. The resampler needs to know what black is: luma 0
//!   for full range, 64 x 64 for limited range, chroma at mid scale (`PlaneBlackLevels`).
//! - **With a colour transform: RGB** (`gbrp16le`). A 3D LUT is defined on RGB, and it is applied
//!   **before** the remap, on the camera's own pixels, so that interpolation and the fade to
//!   black happen on the finished colours (black is then simply 0, 0, 0). The LUT step works in
//!   16 bits so that nothing is rounded to 10 bits in between.
//! - A clip that is not stored as YCbCr at all (RGB or grey) also takes the RGB route.
//!
//! The C# class has a private constructor and exactly three instances (`Rgb`, `YuvFullRange`,
//! `YuvLimitedRange`), which callers compare by reference: that is an enum here.

use super::{Error, Result};
use crate::api::{ColorTransform, ColorTransformKind, MediaInfo};
use crate::projection::pixel_format_family;
use crate::remap::PlaneBlackLevels;

/// Every frame has three planes of the full picture size.
pub(crate) const PLANE_COUNT: i32 = 3;

/// Bytes per sample: 16 bits, low byte first.
pub(crate) const BYTES_PER_SAMPLE: i32 = 2;

/// The code FFmpeg's converter gives to white in 16-bit RGB: 255 x 256. Its high-bit-depth RGB
/// is 8-bit RGB with eight more bits behind the point, not a 0..65535 scale. Measured with FFmpeg
/// 7.1.1: limited-range white (10-bit luma 940, or 8-bit 235) arrives as 65283, mid grey of an
/// 8-bit full-range clip (128) as 32768 = 128 x 256, and the conversion back to YCbCr in the
/// encoding process uses the same scale, so an export round-trips exactly. Whoever turns these
/// samples into 8 bits must therefore divide by 256, not by 257.
pub(crate) const RGB_WHITE_CODE: i32 = u8::MAX as i32 * 256;

/// `Array.MaxLength`: the largest buffer .NET can address.
const ARRAY_MAX_LENGTH: i64 = 0x7FFF_FFC7;

/// The layout of the raw frames; see the module text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PreciseFrameFormat {
    /// Planar RGB, 16 bits (FFmpeg stores the planes in the order green, blue, red). **White is
    /// [`RGB_WHITE_CODE`], not 65535**: see there.
    Rgb,

    /// YCbCr 4:4:4, 16 bits, full range.
    YuvFullRange,

    /// YCbCr 4:4:4, 16 bits, limited range.
    YuvLimitedRange,
}

impl PreciseFrameFormat {
    /// FFmpeg's name of the pixel format.
    pub(crate) fn pixel_format_name(self) -> &'static str {
        match self {
            PreciseFrameFormat::Rgb => "gbrp16le",
            PreciseFrameFormat::YuvFullRange | PreciseFrameFormat::YuvLimitedRange => "yuv444p16le",
        }
    }

    /// True for RGB planes, false for YCbCr planes.
    pub(crate) fn is_rgb(self) -> bool {
        self == PreciseFrameFormat::Rgb
    }

    /// What black is in each plane.
    pub(crate) fn black_levels(self) -> PlaneBlackLevels {
        match self {
            PreciseFrameFormat::Rgb => PlaneBlackLevels::rgb(),
            PreciseFrameFormat::YuvFullRange => PlaneBlackLevels::yuv_full_range(),
            PreciseFrameFormat::YuvLimitedRange => PlaneBlackLevels::yuv_limited_range(),
        }
    }

    /// Chooses the format for an export (see the module text). `source`: the clip; its pixel
    /// format and range tag matter. `color`: the export's colour processing.
    pub(crate) fn for_export(source: &MediaInfo, color: &ColorTransform) -> PreciseFrameFormat {
        if color.kind != ColorTransformKind::None || !is_y_cb_cr_pixel_format(Some(&source.pixel_format)) {
            return PreciseFrameFormat::Rgb;
        }

        // FFmpeg reads YCbCr without a range tag as limited range, and so do players.
        if source.color_range.as_deref() == Some("pc") {
            PreciseFrameFormat::YuvFullRange
        } else {
            PreciseFrameFormat::YuvLimitedRange
        }
    }
}

/// Number of bytes of one frame of the given size in this layout.
///
/// Fails with an argument error when the frame would exceed the largest buffer .NET can address (2 GB).
pub(crate) fn get_frame_bytes(width_pixels: i32, height_pixels: i32) -> Result<i32> {
    let bytes = i64::from(width_pixels)
        .wrapping_mul(i64::from(height_pixels))
        .wrapping_mul(i64::from(PLANE_COUNT))
        .wrapping_mul(i64::from(BYTES_PER_SAMPLE));
    if bytes > ARRAY_MAX_LENGTH {
        return Err(Error::argument(
            format!("A {width_pixels} x {height_pixels} frame is too large to hold in memory as 16-bit planes."),
            "",
        ));
    }

    Ok(bytes as i32)
}

/// True for FFmpeg pixel format names that store YCbCr; see `pixel_format_family::is_y_cb_cr`.
pub(crate) fn is_y_cb_cr_pixel_format(pixel_format_name: Option<&str>) -> bool {
    pixel_format_family::is_y_cb_cr(pixel_format_name)
}
