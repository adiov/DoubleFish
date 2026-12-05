//! Port of src/DoubleFish.Core/Remap/YuvCode.cs.
//!
//! 16-bit R'G'B' to Y'CbCr 4:4:4 rounded to 10 bits, in integers, so that the GPU kernel
//! (`project_yuv` of doublefish-gpu, `projectYuv` of the CUDA source) and the processor give the
//! same codes. Full range, BT.709:
//!
//! ```text
//! Y  = round(1023 x (0.2126 R + 0.7152 G + 0.0722 B))
//! Cb = round(1023 x (B - Y') / 1.8556) + 512,   Cr = round(1023 x (R - Y') / 1.5748) + 512
//! ```
//!
//! with R, G, B = code / 65535. Limited range has 876 and 64 for Y and 896 for the colour
//! differences in place of 1023 and 0; the BT.2020 matrix has 0.2627, 0.6780, 0.0593. The 10-bit
//! code is stored in the high bits of a 16-bit word (code x 64), the layout the NVIDIA encoder reads.
//!
//! These are the factors of the original application's remap kernel
//! (`BicubicRGB48toYCbCr444_10`: 876 / 896 / 64 / 512 limited, the same two matrices), here in
//! 2^30 fixed point instead of its single precision. Its full-range colour differences use 1022;
//! the standard conversion here uses 1023 unless the caller selects the reference export's chroma span.

use std::sync::OnceLock;

use super::parallel::{self, read_u16, SharedFrame};
use super::{fused_multiply_add_f32, Error, Result};
use crate::CancellationToken;

const SHIFT: u32 = 30;
const RED: f64 = 0.2126;
const GREEN: f64 = 0.7152;
const BLUE: f64 = 0.0722;

/// `(long)Math.Round(value)`: halves to even.
fn round_to_i64(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Three rows (Y, Cb, Cr) of R, G, B coefficients and an offset holding the rounding half, all
/// times 2^30: the matrix a GPU projector takes (`RgbProjector::new(.., yuv_matrix)`).
pub fn bt709_full_range_10() -> &'static [i64; 12] {
    static MATRIX: OnceLock<[i64; 12]> = OnceLock::new();
    MATRIX.get_or_init(create_matrix)
}

fn create_matrix() -> [i64; 12] {
    let scale: f64 = 1023.0 / 65535.0 * (1_i64 << SHIFT) as f64;
    const HALF: i64 = 1 << (SHIFT - 1);
    const MIDDLE: i64 = 512 << SHIFT;
    let (y_red, y_green, y_blue) = (round_to_i64(RED * scale), round_to_i64(GREEN * scale), round_to_i64(BLUE * scale));
    let cb_red = round_to_i64(-RED / (2.0 * (1.0 - BLUE)) * scale);
    let cb_green = round_to_i64(-GREEN / (2.0 * (1.0 - BLUE)) * scale);
    let cr_green = round_to_i64(-GREEN / (2.0 * (1.0 - RED)) * scale);
    let cr_blue = round_to_i64(-BLUE / (2.0 * (1.0 - RED)) * scale);

    // Each chroma row sums to zero, so that grey is exactly 512.
    [
        y_red, y_green, y_blue, HALF,
        cb_red, cb_green, -(cb_red + cb_green), MIDDLE + HALF,
        -(cr_green + cr_blue), cr_green, cr_blue, MIDDLE + HALF,
    ]
}

/// The matrix for one pair of H.273 matrix coefficients (1 = BT.709, 9 = BT.2020 non-constant
/// luminance) and range, in the layout of [`bt709_full_range_10`]; (1, full range) is that matrix
/// itself.
///
/// With `ffmpeg_limited_levels` a limited-range matrix holds, instead, what FFmpeg 7.1 does on
/// the other encoder road (`scale=out_range=tv,format=yuv444p16le`, half a 10-bit step added, the
/// low six bits dropped), sample for sample: its 2^15 integer coefficients with a luma row that
/// puts 16-bit white at 60379 (10-bit 943, not 940). Full range is not affected by it.
///
/// Fails with [`Error::ArgumentOutOfRange`] for matrix coefficients other than 1 and 9.
pub fn get_matrix(
    matrix_coefficients: i32,
    full_range: bool,
    ffmpeg_limited_levels: bool,
    use_symmetric_full_range_chroma: bool,
) -> Result<[i64; 12]> {
    if !matches!(matrix_coefficients, 1 | 9) {
        return Err(Error::argument_out_of_range(
            "Only BT.709 (1) and BT.2020 non-constant luminance (9).",
            "matrixCoefficients",
        ));
    }

    if full_range && matrix_coefficients == 1 && !use_symmetric_full_range_chroma {
        return Ok(*bt709_full_range_10());
    }

    if !full_range && ffmpeg_limited_levels {
        // (c . RGB + (black << 15) + 2^14) >> 15, then (+ 32) >> 6: one shift by 21, written as a shift by 30.
        let c: [i64; 9] = if matrix_coefficients == 1 {
            [5983, 20127, 2032, -3298, -11094, 14392, 14392, -13073, -1320]
        } else {
            [7393, 19080, 1669, -4019, -10373, 14392, 14392, -13235, -1158]
        };
        const UP: u32 = SHIFT - 21;
        const ROUNDING: i64 = (1 << 14) + (32 << 15);
        let luma = ((4096_i64 << 15) + ROUNDING) << UP;
        let chroma = ((32768_i64 << 15) + ROUNDING) << UP;
        return Ok([
            c[0] << UP, c[1] << UP, c[2] << UP, luma,
            c[3] << UP, c[4] << UP, c[5] << UP, chroma,
            c[6] << UP, c[7] << UP, c[8] << UP, chroma,
        ]);
    }

    let (red, green, blue) = if matrix_coefficients == 1 { (RED, GREEN, BLUE) } else { (0.2627, 0.6780, 0.0593) };
    let luma_scale: f64 = (if full_range { 1023.0 } else { 876.0 }) / 65535.0 * (1_i64 << SHIFT) as f64;
    let full_range_chroma_span: f64 = if use_symmetric_full_range_chroma { 1022.0 } else { 1023.0 };
    let chroma_scale: f64 = (if full_range { full_range_chroma_span } else { 896.0 }) / 65535.0 * (1_i64 << SHIFT) as f64;
    const HALF: i64 = 1 << (SHIFT - 1);
    const MIDDLE: i64 = 512 << SHIFT;
    let black: i64 = if full_range { 0 } else { 64 << SHIFT };
    let (y_red, y_green, y_blue) =
        (round_to_i64(red * luma_scale), round_to_i64(green * luma_scale), round_to_i64(blue * luma_scale));
    let cb_red = round_to_i64(-red / (2.0 * (1.0 - blue)) * chroma_scale);
    let cb_green = round_to_i64(-green / (2.0 * (1.0 - blue)) * chroma_scale);
    let cr_green = round_to_i64(-green / (2.0 * (1.0 - red)) * chroma_scale);
    let cr_blue = round_to_i64(-blue / (2.0 * (1.0 - red)) * chroma_scale);
    Ok([
        y_red, y_green, y_blue, black + HALF,
        cb_red, cb_green, -(cb_red + cb_green), MIDDLE + HALF,
        -(cr_green + cr_blue), cr_green, cr_blue, MIDDLE + HALF,
    ])
}

fn checked_plane(width: i32, height: i32) -> Result<i32> {
    width.checked_mul(height).ok_or(Error::Overflow)
}

/// One pixel of [`from_planar_rgb`]: the three 10-bit codes in the high bits of 16-bit words.
#[inline(always)]
fn convert_with_matrix(m: &[i64; 12], red: i64, green: i64, blue: i64) -> [u16; 3] {
    let mut codes = [0_u16; 3];
    for (row, code) in codes.iter_mut().enumerate() {
        let value = ((m[4 * row] * red) + (m[(4 * row) + 1] * green) + (m[(4 * row) + 2] * blue) + m[(4 * row) + 3]) >> SHIFT;
        *code = (value.clamp(0, 1023) << 6) as u16;
    }

    codes
}

/// Converts one frame of G, B, R planes (`gbrp16le`) to Y, Cb, Cr planes of the same size with a
/// matrix from [`get_matrix`] (the C# overload without a matrix uses [`bt709_full_range_10`]).
pub fn from_planar_rgb(planar_rgb: &[u8], planar_yuv: &mut [u8], width: i32, height: i32, matrix: &[i64]) -> Result<()> {
    let plane = checked_plane(width, height)?;
    if plane < 0 || planar_rgb.len() as i64 != i64::from(plane) * 6 || planar_yuv.len() as i64 != i64::from(plane) * 6 {
        return Err(Error::argument("Both frames must hold three 16-bit planes of the given size.", ""));
    }

    let matrix: &[i64; 12] =
        matrix.try_into().map_err(|_| Error::argument("The matrix holds three rows of four values.", "matrix"))?;
    let plane = plane as usize;
    let width = width as usize;
    let output = SharedFrame::new(planar_yuv);
    parallel::for_each_row(height as usize, None, &CancellationToken::none(), |y| {
        for index in y * width..(y + 1) * width {
            let green = i64::from(read_u16(planar_rgb, index));
            let blue = i64::from(read_u16(planar_rgb, plane + index));
            let red = i64::from(read_u16(planar_rgb, (2 * plane) + index));
            let codes = convert_with_matrix(matrix, red, green, blue);
            for (row, code) in codes.into_iter().enumerate() {
                // SAFETY: pixel `index` lies in row `y`, which belongs to this worker alone.
                unsafe { output.write_u16((row * plane) + index, code) };
            }
        }

        Ok(())
    })
}

/// The C# `FromPlanarRgb(planarRgb, planarYuv, ..)` called with the same buffer for both
/// arguments: converts the frame in place.
pub fn from_planar_rgb_in_place(frame: &mut [u8], width: i32, height: i32, matrix: &[i64]) -> Result<()> {
    let plane = checked_plane(width, height)?;
    if plane < 0 || frame.len() as i64 != i64::from(plane) * 6 {
        return Err(Error::argument("Both frames must hold three 16-bit planes of the given size.", ""));
    }

    let matrix: &[i64; 12] =
        matrix.try_into().map_err(|_| Error::argument("The matrix holds three rows of four values.", "matrix"))?;
    let plane = plane as usize;
    let width = width as usize;
    let shared = SharedFrame::new(frame);
    parallel::for_each_row(height as usize, None, &CancellationToken::none(), |y| {
        for index in y * width..(y + 1) * width {
            // SAFETY: the three samples of pixel `index` (row `y`) belong to this worker alone;
            // all three are read before any is written.
            unsafe {
                let read = |sample: usize| i64::from(read_u16(shared.bytes(2 * sample, 2), 0));
                let green = read(index);
                let blue = read(plane + index);
                let red = read((2 * plane) + index);
                let codes = convert_with_matrix(matrix, red, green, blue);
                for (row, code) in codes.into_iter().enumerate() {
                    shared.write_u16((row * plane) + index, code);
                }
            }
        }

        Ok(())
    })
}

/// Overwrites full-range projected RGB16 with the reference export's 10-bit YCbCr 4:4:4 codes
/// (in the low ten bits, or the high ten with `left_align`).
pub fn from_planar_rgb_to_444(
    frame: &mut [u8],
    width: i32,
    height: i32,
    matrix_coefficients: i32,
    full_range: bool,
    cancellation_token: &CancellationToken,
    left_align: bool,
) -> Result<()> {
    let plane = checked_plane(width, height)?;
    if width <= 0 || height <= 0 || frame.len() as i64 != i64::from(plane.checked_mul(6).ok_or(Error::Overflow)?) {
        return Err(Error::argument("The frame must hold three 16-bit planes of the given size.", "frame"));
    }

    let packing = Packing444::new(matrix_coefficients, full_range)?;
    let shift = if left_align { 6 } else { 0 };
    let plane = plane as usize;
    let width = width as usize;
    let shared = SharedFrame::new(frame);
    parallel::for_each_row(height as usize, None, cancellation_token, |y| {
        let end = (y + 1) * width;
        for index in y * width..end {
            // SAFETY: the three samples of pixel `index` (row `y`) belong to this worker alone;
            // all three are read before any is written.
            unsafe {
                let read = |sample: usize| read_u16(shared.bytes(2 * sample, 2), 0);
                let (luma, cb, cr) = packing.convert(read((2 * plane) + index), read(index), read(plane + index), 1.0);
                shared.write_u16(index, luma << shift);
                shared.write_u16(plane + index, cb << shift);
                shared.write_u16((2 * plane) + index, cr << shift);
            }
        }

        Ok(())
    })
}

fn get_matrix_coefficients(matrix_coefficients: i32) -> Result<(f32, f32, f32)> {
    match matrix_coefficients {
        1 => Ok((RED as f32, GREEN as f32, BLUE as f32)),
        9 => Ok((0.2627, 0.6780, 0.0593)),
        _ => Err(Error::argument_out_of_range(
            "Only BT.709 (1) and BT.2020 non-constant luminance (9) are supported.",
            "matrixCoefficients",
        )),
    }
}

/// Single-precision packing for full-range RGB16 and planar 10-bit video. The fields are what the
/// `Packing444` of doublefish-gpu holds; [`Self::factors`] gives them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Packing444 {
    matrix_coefficients: i32,
    full_range: bool,
    kr: f32,
    kg: f32,
    kb: f32,
    blue_complement: f32,
    red_complement: f32,
    luma_span: f32,
    chroma_span: f32,
}

impl Packing444 {
    /// The packing for H.273 matrix coefficients 1 (BT.709) or 9 (BT.2020) and a range.
    pub fn new(matrix_coefficients: i32, full_range: bool) -> Result<Packing444> {
        let (kr, kg, kb) = get_matrix_coefficients(matrix_coefficients)?;
        Ok(Packing444 {
            matrix_coefficients,
            full_range,
            kr,
            kg,
            kb,
            // Subtract the rounded coefficients in single precision, including BT.2020's red complement.
            blue_complement: 1.0 - kb,
            red_complement: 1.0 - kr,
            luma_span: if full_range { 1023.0 } else { 876.0 },
            chroma_span: if full_range { 1022.0 } else { 896.0 },
        })
    }

    /// The H.273 matrix coefficients.
    pub fn matrix_coefficients(&self) -> i32 {
        self.matrix_coefficients
    }

    /// Whether the codes span the full range.
    pub fn full_range(&self) -> bool {
        self.full_range
    }

    /// The luma code of black: 0 for full range, 64 for limited range.
    pub fn black_luma(&self) -> u16 {
        if self.full_range {
            0
        } else {
            64
        }
    }

    /// The seven single-precision factors, in the order kr, kg, kb, blue complement, red
    /// complement, luma span, chroma span.
    // GPU seam: doublefish-gpu. Its `Packing444` holds the matrix coefficients and the range and
    // has these factors in its kernel (`gpu_projectors::GpuRgbProjector::try_project_yuv`).
    pub fn factors(&self) -> [f32; 7] {
        [self.kr, self.kg, self.kb, self.blue_complement, self.red_complement, self.luma_span, self.chroma_span]
    }

    /// One pixel: 16-bit R, G, B, faded by `opacity`, to 10-bit Y, Cb, Cr codes in the low ten bits.
    #[inline]
    pub fn convert(&self, red: u16, green: u16, blue: u16, opacity: f32) -> (u16, u16, u16) {
        let r = f32::from(red) / 65535.0 * opacity;
        let g = f32::from(green) / 65535.0 * opacity;
        let b = f32::from(blue) / 65535.0 * opacity;
        let luma = fused_multiply_add_f32(b, self.kb, fused_multiply_add_f32(r, self.kr, g * self.kg));
        let cb = ((b - luma) * 0.5) / self.blue_complement;
        let cr = ((r - luma) * 0.5) / self.red_complement;
        (
            quantize_10(luma, self.luma_span, f32::from(self.black_luma())),
            quantize_10(cb, self.chroma_span, 512.0),
            quantize_10(cr, self.chroma_span, 512.0),
        )
    }
}

// FFmpeg yuv444p10le holds each code in the low ten bits.
#[inline]
fn quantize_10(value: f32, span: f32, offset: f32) -> u16 {
    ((fused_multiply_add_f32(value, span, offset) + 0.5) as i32).clamp(0, 1023) as u16
}

/// Converts projected RGB16 to limited-range BT.709 with left-sited 8-bit 4:2:0 chroma.
pub fn from_planar_rgb_to_limited_420(
    planar_rgb: &[u8],
    planar_yuv: &mut [u8],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
    drop_alternate_rows: bool,
) -> Result<()> {
    let source_plane = checked_plane(width, height)?;
    let row_step = if drop_alternate_rows { 2 } else { 1 };
    let output_height = height / row_step;
    let plane = checked_plane(width, output_height)?;
    let chroma_plane = plane / 4;
    if width <= 0
        || height <= 0
        || width % 2 != 0
        || height % (2 * row_step) != 0
        || planar_rgb.len() as i64 != i64::from(source_plane.checked_mul(6).ok_or(Error::Overflow)?)
        || planar_yuv.len() as i64 != i64::from(plane.checked_add(2 * chroma_plane).ok_or(Error::Overflow)?)
    {
        return Err(Error::argument("The RGB and 4:2:0 frames must have the given even dimensions.", ""));
    }

    let (width, source_plane, plane, chroma_plane, row_step) =
        (width as usize, source_plane as usize, plane as usize, chroma_plane as usize, row_step as usize);
    let blue_complement = (1.0 - BLUE) as f32;
    let red_complement = (1.0 - RED) as f32;
    let quantize = |value: f32, span: f32, offset: f32| -> u8 {
        ((fused_multiply_add_f32(value, span, offset) + 0.5) as i32).clamp(0, 255) as u8
    };
    let output = SharedFrame::new(planar_yuv);
    parallel::for_each_row(output_height as usize / 2, None, cancellation_token, |pair| {
        let top = pair * 2 * width;
        let bottom = top + width;
        let source_top = top * row_step;
        let source_bottom = bottom * row_step;
        let mut chroma = plane + pair * (width / 2);
        // SAFETY: the two luma rows and the chroma row of this pair belong to this worker alone.
        let write = |index: usize, value: u8| unsafe { output.bytes(index, 1)[0] = value };
        for column in (0..width).step_by(2) {
            let (tl, bl) = (top + column, bottom + column);
            let (source_tl, source_bl) = (source_top + column, source_bottom + column);
            let (luma_top, red_top, blue_top) = read_bt709_luma(source_tl, planar_rgb, source_plane);
            let (luma_bottom, red_bottom, blue_bottom) = read_bt709_luma(source_bl, planar_rgb, source_plane);
            write(tl, quantize(luma_top, 219.0, 16.0));
            write(bl, quantize(luma_bottom, 219.0, 16.0));
            write(tl + 1, quantize(read_bt709_luma(source_tl + 1, planar_rgb, source_plane).0, 219.0, 16.0));
            write(bl + 1, quantize(read_bt709_luma(source_bl + 1, planar_rgb, source_plane).0, 219.0, 16.0));

            // Average the two left-side colour differences before rounding to an output code.
            let cb_top = ((blue_top - luma_top) * 0.5) / blue_complement;
            let cb_bottom = ((blue_bottom - luma_bottom) * 0.5) / blue_complement;
            let cr_top = ((red_top - luma_top) * 0.5) / red_complement;
            let cr_bottom = ((red_bottom - luma_bottom) * 0.5) / red_complement;
            write(chroma, quantize((cb_top + cb_bottom) * 0.5, 224.0, 128.0));
            write(chroma + chroma_plane, quantize((cr_top + cr_bottom) * 0.5, 224.0, 128.0));
            chroma += 1;
        }

        Ok(())
    })
}

/// Converts the H.264 writer's projected RGB24 picture to planar video-range Rec.709 4:2:0.
pub fn from_packed_rgb24_to_limited_420(
    packed_rgb: &[u8],
    planar_yuv: &mut [u8],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
    drop_alternate_rows: bool,
) -> Result<()> {
    from_packed_rgb24_to_420(packed_rgb, planar_yuv, width, height, cancellation_token, false, drop_alternate_rows, 1)
}

/// Converts projected RGB24 to full-range 4:2:0 with left-sited chroma (the C# default for
/// `matrix_coefficients` is 1).
pub fn from_packed_rgb24_to_full_420(
    packed_rgb: &[u8],
    planar_yuv: &mut [u8],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
    matrix_coefficients: i32,
) -> Result<()> {
    from_packed_rgb24_to_420(packed_rgb, planar_yuv, width, height, cancellation_token, true, false, matrix_coefficients)
}

#[allow(clippy::too_many_arguments)]
fn from_packed_rgb24_to_420(
    packed_rgb: &[u8],
    planar_yuv: &mut [u8],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
    full_range: bool,
    drop_alternate_rows: bool,
    matrix_coefficients: i32,
) -> Result<()> {
    let (kr, kg, kb) = get_matrix_coefficients(matrix_coefficients)?;
    let blue_complement = 1.0 - kb;
    let red_complement = 1.0 - kr;
    // The spans and the offsets are integers in the C# and become single precision in `Quantize`.
    let luma_span: f32 = if full_range { 255.0 } else { 219.0 };
    let luma_offset: f32 = if full_range { 0.0 } else { 16.0 };
    let chroma_span: f32 = if full_range { 254.0 } else { 224.0 };
    let row_step = if drop_alternate_rows { 2 } else { 1 };
    let output_height = height / row_step;
    let pixels = checked_plane(width, output_height)?;
    let chroma_plane = pixels / 4;
    if width <= 0
        || height <= 0
        || width % 2 != 0
        || height % (2 * row_step) != 0
        || packed_rgb.len() as i64
            != i64::from(checked_plane(width, height)?.checked_mul(3).ok_or(Error::Overflow)?)
        || planar_yuv.len() as i64 != i64::from(pixels.checked_add(2 * chroma_plane).ok_or(Error::Overflow)?)
    {
        return Err(Error::argument("The RGB24 and 4:2:0 frames must have the given even dimensions.", ""));
    }

    let (width, pixels, chroma_plane, row_step) = (width as usize, pixels as usize, chroma_plane as usize, row_step as usize);
    let read_luma = |pixel: usize| -> (f32, f32, f32) {
        let offset = pixel * 3;
        let red = f32::from(packed_rgb[offset]) / 255.0;
        let green = f32::from(packed_rgb[offset + 1]) / 255.0;
        let blue = f32::from(packed_rgb[offset + 2]) / 255.0;
        (green * kg + red * kr + blue * kb, red, blue)
    };
    let quantize =
        |value: f32, range: f32, offset: f32| -> u8 { ((value * range + offset + 0.5) as i32).clamp(0, 255) as u8 };
    let output = SharedFrame::new(planar_yuv);
    parallel::for_each_row(output_height as usize / 2, None, cancellation_token, |pair| {
        let top = pair * 2 * width;
        let bottom = top + width;
        let source_top = top * row_step;
        let source_bottom = bottom * row_step;
        let mut chroma = pixels + pair * (width / 2);
        // SAFETY: the two luma rows and the chroma row of this pair belong to this worker alone.
        let write = |index: usize, value: u8| unsafe { output.bytes(index, 1)[0] = value };
        for column in (0..width).step_by(2) {
            let top_left = top + column;
            let bottom_left = bottom + column;
            let source_top_left = source_top + column;
            let source_bottom_left = source_bottom + column;
            let (luma_top, red_top, blue_top) = read_luma(source_top_left);
            let (luma_bottom, red_bottom, blue_bottom) = read_luma(source_bottom_left);
            write(top_left, quantize(luma_top, luma_span, luma_offset));
            write(bottom_left, quantize(luma_bottom, luma_span, luma_offset));
            write(top_left + 1, quantize(read_luma(source_top_left + 1).0, luma_span, luma_offset));
            write(bottom_left + 1, quantize(read_luma(source_bottom_left + 1).0, luma_span, luma_offset));

            let cb_top = (blue_top - luma_top) * 0.5 / blue_complement;
            let cb_bottom = (blue_bottom - luma_bottom) * 0.5 / blue_complement;
            let cr_top = (red_top - luma_top) * 0.5 / red_complement;
            let cr_bottom = (red_bottom - luma_bottom) * 0.5 / red_complement;
            write(chroma, quantize((cb_top + cb_bottom) * 0.5, chroma_span, 128.0));
            write(chroma + chroma_plane, quantize((cr_top + cr_bottom) * 0.5, chroma_span, 128.0));
            chroma += 1;
        }

        Ok(())
    })
}

/// The BT.709 luma of one pixel of G, B, R planes, with its red and blue: (luma, red, blue), each 0 to 1.
fn read_bt709_luma(index: usize, rgb: &[u8], plane: usize) -> (f32, f32, f32) {
    let green = f32::from(read_u16(rgb, index)) / 65535.0;
    let blue = f32::from(read_u16(rgb, plane + index)) / 65535.0;
    let red = f32::from(read_u16(rgb, (2 * plane) + index)) / 65535.0;
    (fused_multiply_add_f32(blue, BLUE as f32, fused_multiply_add_f32(red, RED as f32, green * GREEN as f32)), red, blue)
}
