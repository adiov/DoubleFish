//! Port of src/DoubleFish.Core/Remap/RemapSample.cs.

use super::{Error, Result};
use crate::support::dotnet_math;

/// Where one output pixel takes its value from, exactly as the lens model computes it (double
/// precision, before packing into a [`RemapSample`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RemapSourcePosition {
    /// Horizontal position in the source frame as a continuous pixel index: a whole number is the
    /// centre of a pixel, 0 the centre of the leftmost one. (The lens model's frame coordinate
    /// minus half a pixel.)
    pub x_pixel_index: f64,

    /// Vertical position as a continuous pixel index, 0 = centre of the top row, growing downwards.
    pub y_pixel_index: f64,

    /// 1 = show the picture, 0 = black, in between on a mask fade. 0 also when the position is off the source frame.
    pub opacity: f64,

    /// Angle between the pixel's ray and the lens axis, in degrees.
    pub field_angle_degrees: f64,
}

impl RemapSourcePosition {
    /// Creates a position from its four values, in the order of the C# record.
    pub const fn new(x_pixel_index: f64, y_pixel_index: f64, opacity: f64, field_angle_degrees: f64) -> RemapSourcePosition {
        RemapSourcePosition { x_pixel_index, y_pixel_index, opacity, field_angle_degrees }
    }
}

/// One entry of a remap map: the packed form of a [`RemapSourcePosition`], 8 bytes per output pixel.
///
/// **Why this form.** A map for an 8192 x 4096 output has 33.5 million entries, so the entry size
/// decides the memory use. It is also the form the resampler wants: a whole source pixel to start
/// from and a sub-pixel phase that indexes a table of ready-made interpolation weights.
///
/// **What is lost.** The position is rounded to 1/256 of a source pixel
/// ([`Self::PHASE_STEPS_PER_PIXEL`]), an error of at most 1/512 = 0.002 source pixels. Opacity is
/// rounded to 1/65535.
///
/// **Layout.** `[StructLayout(LayoutKind.Sequential, Pack = 2)]` in the C#: 8 bytes without
/// padding (i16 column, i16 row, u8 phase x, u8 phase y, u16 opacity), which is also the
/// `MapSample` of the GPU kernels (doublefish-gpu). [`Self::as_bytes`] gives a map in that form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RemapSample {
    /// Index of the source pixel column at or to the left of the sample position (the floor of
    /// the position). -1 when the position lies between the frame's left edge and the centre of pixel 0.
    pub source_column: i16,

    /// Index of the source pixel row at or above the sample position; -1 between the frame's top edge and the centre of row 0.
    pub source_row: i16,

    /// How far the sample lies to the right of the centre of `source_column`, in 1/256 pixel (0 to 255).
    pub phase_x: u8,

    /// How far the sample lies below the centre of `source_row`, in 1/256 pixel (0 to 255).
    pub phase_y: u8,

    /// Opacity in 1/65535: 65535 = picture, 0 = black.
    pub opacity_of_65535: u16,
}

const _: () = assert!(std::mem::size_of::<RemapSample>() == 8 && std::mem::align_of::<RemapSample>() == 2);

/// log2 of [`RemapSample::PHASE_STEPS_PER_PIXEL`].
const PHASE_BITS: u32 = 8;

impl RemapSample {
    /// Number of sub-pixel steps one source pixel is divided into.
    pub const PHASE_STEPS_PER_PIXEL: i32 = 256;

    /// The `opacity_of_65535` value that means fully opaque.
    pub const FULL_OPACITY: u16 = u16::MAX;

    /// Largest source frame width or height that the 16-bit pixel indices can address.
    pub const MAX_SOURCE_SIZE_PIXELS: i32 = i16::MAX as i32;

    /// The position this entry stands for, as a continuous pixel index (whole number = pixel centre).
    pub fn x_pixel_index(&self) -> f64 {
        f64::from(self.source_column) + (f64::from(self.phase_x) / f64::from(Self::PHASE_STEPS_PER_PIXEL))
    }

    /// The vertical position this entry stands for, as a continuous pixel index.
    pub fn y_pixel_index(&self) -> f64 {
        f64::from(self.source_row) + (f64::from(self.phase_y) / f64::from(Self::PHASE_STEPS_PER_PIXEL))
    }

    /// Opacity as a fraction from 0 to 1.
    pub fn opacity(&self) -> f64 {
        f64::from(self.opacity_of_65535) / f64::from(Self::FULL_OPACITY)
    }

    /// Packs a computed position: rounds the position to the nearest 1/256 pixel and the opacity
    /// to the nearest 1/65535. The pixel indices must lie within the 16-bit range (the map builder
    /// only packs positions on the source frame); otherwise [`Error::Overflow`], the C#'s `checked`.
    pub fn pack(position: &RemapSourcePosition) -> Result<RemapSample> {
        // Fixed point with 8 fractional bits; the shift floors towards minus
        // infinity, so -0.5 becomes pixel -1, phase 128.
        let steps = f64::from(Self::PHASE_STEPS_PER_PIXEL);
        let x256 = ((position.x_pixel_index * steps) + 0.5).floor() as i64;
        let y256 = ((position.y_pixel_index * steps) + 0.5).floor() as i64;
        let opacity = dotnet_math::clamp(position.opacity, 0.0, 1.0);
        let phase_mask = i64::from(Self::PHASE_STEPS_PER_PIXEL - 1);

        Ok(RemapSample {
            source_column: i16::try_from(x256 >> PHASE_BITS).map_err(|_| Error::Overflow)?,
            source_row: i16::try_from(y256 >> PHASE_BITS).map_err(|_| Error::Overflow)?,
            phase_x: (x256 & phase_mask) as u8,
            phase_y: (y256 & phase_mask) as u8,
            opacity_of_65535: ((opacity * f64::from(Self::FULL_OPACITY)) + 0.5).floor() as i32 as u16,
        })
    }

    /// A stretch of map entries as raw bytes, 8 per entry, in the machine's byte order (the layout
    /// the GPU projector's map buffer has on the little-endian targets).
    pub fn as_bytes(samples: &[RemapSample]) -> &[u8] {
        // SAFETY: `RemapSample` is `repr(C)`, 8 bytes, has no padding (asserted above) and every
        // bit pattern of its bytes is initialised data.
        unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), std::mem::size_of_val(samples)) }
    }
}
