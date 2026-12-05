//! Port of src/DoubleFish.Core/Color/R5CMp4RgbConverter.cs.
//!
//! Decodes the measured SDR, HDR and full-range Log 3 colour paths of dual-fisheye R5 C MP4 exports.
//!
//! Frames are byte buffers as in the C#; 16-bit samples in them are little-endian (the C#
//! reinterprets the bytes with `MemoryMarshal.Cast` on little-endian machines).

use std::sync::Mutex;

use rayon::prelude::*;

use super::r5c_avc_vertical_filter;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{CanonLog3Mp4Gamut, ColorTransform, ColorTransformKind, MediaInfo};
use crate::support::{dotnet_path, dotnet_text};
use crate::CancellationToken;

const RGB_CHANNELS: usize = 3;
const CHROMA_WIDTH_DIVISOR: usize = 2;
const BT709: i32 = 1;
const BT2020_NON_CONSTANT: i32 = 9;
/// `sizeof(ushort)`.
const WORD_BYTES: usize = 2;
static LUMA10: [i32; 1024] = build_10_bit_levels(876, 0);
static CHROMA10: [i32; 1024] = build_10_bit_levels(896, 512);

pub(crate) struct R5CMp4RgbConverter {
    width: usize,
    height: usize,
    luma_samples: usize,
    chroma_width: usize,
    chroma_height: usize,
    eight_bit: bool,
    chroma420: bool,
    full_range: bool,
    twelve_bit_log_input: bool,
    share_full_range_chroma_pairs: bool,
    filter_avc: bool,
    promoted_avc_frame_bytes: usize,
    red_from_cr: f32,
    green_from_cb: f32,
    green_from_cr: f32,
    blue_from_cb: f32,
    /// `ParallelOptions.CancellationToken` in the C#.
    cancellation_token: CancellationToken,
    source_frame_bytes: usize,
    destination_frame_bytes: usize,
    matrix_coefficients: i32,
    /// Stands in for `ArrayPool<byte>.Shared`: the buffer of the reconstructed AVC frame, kept
    /// between frames. It is not cleared; the reconstruction overwrites all of it.
    reconstructed_avc: Mutex<Vec<u8>>,
}

impl R5CMp4RgbConverter {
    #[allow(clippy::too_many_arguments)]
    fn new(
        source: &MediaInfo,
        eight_bit: bool,
        chroma420: bool,
        full_range: bool,
        matrix_coefficients: i32,
        cancellation_token: &CancellationToken,
        promote_avc: bool,
        share_full_range_chroma_pairs: bool,
        twelve_bit_log_input: bool,
    ) -> R5CMp4RgbConverter {
        // `try_create` has checked that the sizes are positive and that the frame fits an `int`.
        let width = source.width as usize;
        let height = source.height as usize;
        let own_chroma420 = chroma420 && !promote_avc;
        // The measured BT.2020 inverse uses these six-decimal coefficients before rounding to RGB10.
        let (red_from_cr, green_from_cb, green_from_cr, blue_from_cb) =
            if matrix_coefficients == BT2020_NON_CONSTANT {
                (1.474609_f32, 0.164551_f32, 0.571289_f32, 1.881348_f32)
            } else {
                (1.5748_f32, 0.1873_f32, 0.4681_f32, 1.8556_f32)
            };
        let luma_samples = width * height;
        let chroma_width = width / CHROMA_WIDTH_DIVISOR;
        R5CMp4RgbConverter {
            width,
            height,
            luma_samples,
            chroma_width,
            chroma_height: if own_chroma420 { height / 2 } else { height },
            eight_bit: eight_bit && !promote_avc,
            chroma420: own_chroma420,
            full_range,
            twelve_bit_log_input,
            share_full_range_chroma_pairs,
            filter_avc: r5c_avc_vertical_filter::matches_source(source),
            promoted_avc_frame_bytes: if promote_avc { 2 * luma_samples * WORD_BYTES } else { 0 },
            red_from_cr,
            green_from_cb,
            green_from_cr,
            blue_from_cb,
            cancellation_token: cancellation_token.clone(),
            // The size of the frame as the decoder delivers it, before any promotion.
            source_frame_bytes: (luma_samples + 2 * chroma_width * (if chroma420 { height / 2 } else { height }))
                * (if eight_bit { 1 } else { WORD_BYTES }),
            destination_frame_bytes: luma_samples * RGB_CHANNELS * WORD_BYTES,
            matrix_coefficients,
            reconstructed_avc: Mutex::new(Vec::new()),
        }
    }

    /// `SourceFrameBytes` (an `int` in the C#).
    pub(crate) fn source_frame_bytes(&self) -> usize {
        self.source_frame_bytes
    }

    /// `DestinationFrameBytes` (an `int` in the C#).
    pub(crate) fn destination_frame_bytes(&self) -> usize {
        self.destination_frame_bytes
    }

    pub(crate) fn matrix_coefficients(&self) -> i32 {
        self.matrix_coefficients
    }

    pub(crate) fn is_full_range(&self) -> bool {
        self.full_range
    }

    pub(crate) fn uses_bt2020(&self) -> bool {
        self.matrix_coefficients == BT2020_NON_CONSTANT
    }

    /// The caller verifies the camera and lens in the clip metadata before selecting this converter.
    ///
    /// The C# defaults of `promote_sdr_avc`, `preview_rgb24` and `twelve_bit_log_input` are false.
    pub(crate) fn try_create(
        source: &MediaInfo,
        color: &ColorTransform,
        cancellation_token: &CancellationToken,
        promote_sdr_avc: bool,
        preview_rgb24: bool,
        twelve_bit_log_input: bool,
    ) -> Option<R5CMp4RgbConverter> {
        if source.is_still_image
            || color.kind != ColorTransformKind::None
            || !dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&source.path), ".mp4")
            || source.width < 2
            || (source.width & 1) != 0
            || source.height <= 0
            || i64::from(source.width) * i64::from(source.height) > i64::from(i32::MAX / (RGB_CHANNELS * WORD_BYTES) as i32)
        {
            return None;
        }

        let range = source.color_range.as_deref();
        let primaries = source.color_primaries.as_deref();
        let matrix = source.color_matrix.as_deref();
        let transfer = source.color_transfer.as_deref();
        let recorded_log3 = source.has_recorded_canon_log3;
        let matrix_coefficients = if source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt709) {
            BT709
        } else if source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt2020) {
            BT2020_NON_CONSTANT
        } else if range == Some("tv")
            && primaries == Some("bt709")
            && matrix == Some("bt709")
            && transfer == Some("bt709")
            && !recorded_log3
        {
            BT709
        } else if range == Some("tv")
            && primaries == Some("bt2020")
            && matrix == Some("bt2020nc")
            && matches!(transfer, Some("smpte2084" | "arib-std-b67"))
            && !recorded_log3
        {
            BT2020_NON_CONSTANT
        } else if range == Some("pc")
            && primaries.is_none()
            && matrix == Some("bt709")
            && transfer.is_none()
            && recorded_log3
        {
            BT709
        } else {
            return None;
        };

        let full_range = range == Some("pc") || source.recorded_canon_log3_mp4_gamut.is_some();
        let native_avc_size = matches!(source.width, 3840 | 4096) && source.height == 2160;
        let token = cancellation_token;
        match (source.video_codec.as_str(), source.pixel_format.as_str(), source.bit_depth) {
            ("h264", "yuv420p", 8) if promote_sdr_avc && r5c_avc_vertical_filter::matches_source(source) => Some(
                R5CMp4RgbConverter::new(source, true, true, full_range, matrix_coefficients, token, true, false, false),
            ),
            ("h264", "yuv420p", 8) if !full_range && matrix_coefficients == BT709 && (source.height & 1) == 0 => Some(
                R5CMp4RgbConverter::new(source, true, true, full_range, matrix_coefficients, token, false, false, false),
            ),
            ("h264", "yuv420p", 8)
                if native_avc_size && !full_range && matrix_coefficients == BT2020_NON_CONSTANT =>
            {
                Some(R5CMp4RgbConverter::new(
                    source,
                    true,
                    true,
                    full_range,
                    matrix_coefficients,
                    token,
                    true,
                    false,
                    false,
                ))
            }
            ("h264", "yuv420p" | "yuvj420p", 8)
                if native_avc_size
                    && source.has_recorded_canon_log3_cinema_gamut
                    && primaries.is_none()
                    && transfer.is_none()
                    && full_range
                    && matrix_coefficients == BT709 =>
            {
                Some(R5CMp4RgbConverter::new(
                    source,
                    true,
                    true,
                    full_range,
                    matrix_coefficients,
                    token,
                    true,
                    preview_rgb24,
                    twelve_bit_log_input,
                ))
            }
            ("hevc", "yuv420p10le", 10) if (source.height & 1) == 0 => Some(R5CMp4RgbConverter::new(
                source,
                false,
                true,
                full_range,
                matrix_coefficients,
                token,
                false,
                preview_rgb24,
                twelve_bit_log_input && full_range,
            )),
            ("hevc", "yuv422p10le", 10) => Some(R5CMp4RgbConverter::new(
                source,
                false,
                false,
                full_range,
                matrix_coefficients,
                token,
                false,
                preview_rgb24,
                twelve_bit_log_input && full_range,
            )),
            _ => None,
        }
    }

    /// Converts one tightly packed planar Y, Cb, Cr frame to planar little-endian G, B, R.
    ///
    /// The C# also refuses overlapping buffers; a shared and an exclusive slice cannot overlap.
    ///
    /// # Errors
    /// [`Error::Argument`] for a buffer of the wrong length; [`Error::Cancelled`].
    pub(crate) fn convert(&self, planar_yuv: &[u8], planar_gbr16: &mut [u8]) -> Result<()> {
        if planar_yuv.len() != self.source_frame_bytes {
            return Err(Error::Argument("Unexpected planar YUV frame length. (Parameter 'planarYuv')".to_string()));
        }
        if planar_gbr16.len() != self.destination_frame_bytes {
            return Err(Error::Argument("Unexpected planar RGB frame length. (Parameter 'planarGbr16')".to_string()));
        }

        let reconstruct = self.promoted_avc_frame_bytes != 0 || self.filter_avc;
        let mut reconstructed_avc = if reconstruct { self.rent_reconstructed_avc() } else { Vec::new() };
        let result = self.convert_with(planar_yuv, planar_gbr16, &mut reconstructed_avc);
        if reconstruct {
            self.return_reconstructed_avc(reconstructed_avc);
        }
        result
    }

    fn convert_with(&self, planar_yuv: &[u8], planar_gbr16: &mut [u8], reconstructed_avc: &mut Vec<u8>) -> Result<()> {
        let width = self.width as i32;
        let height = self.height as i32;
        let planar_yuv = if self.promoted_avc_frame_bytes != 0 {
            reconstructed_avc.resize(self.promoted_avc_frame_bytes, 0);
            r5c_avc_vertical_filter::promote_picture_420_to_422(
                planar_yuv,
                reconstructed_avc,
                width,
                height,
                self.full_range,
                &self.cancellation_token,
            )?;
            &reconstructed_avc[..]
        } else if self.filter_avc {
            reconstructed_avc.resize(self.source_frame_bytes, 0);
            r5c_avc_vertical_filter::filter_limited_420(
                planar_yuv,
                reconstructed_avc,
                width,
                height,
                &self.cancellation_token,
            )?;
            &reconstructed_avc[..]
        } else {
            planar_yuv
        };

        throw_if_cancellation_requested(&self.cancellation_token)?;
        let width = self.width;
        let plane_bytes = self.luma_samples * WORD_BYTES;
        let row_bytes = width * WORD_BYTES;
        let (green_plane, rest) = planar_gbr16.split_at_mut(plane_bytes);
        let (blue_plane, red_plane) = rest.split_at_mut(plane_bytes);
        green_plane
            .par_chunks_mut(row_bytes)
            .zip(blue_plane.par_chunks_mut(row_bytes))
            .zip(red_plane.par_chunks_mut(row_bytes))
            .enumerate()
            .try_for_each_init(
                || vec![0_u16; width * RGB_CHANNELS],
                |channels, (row, ((green_row, blue_row), red_row))| {
                    throw_if_cancellation_requested(&self.cancellation_token)?;
                    let (red, rest) = channels.split_at_mut(width);
                    let (green, blue) = rest.split_at_mut(width);
                    if self.eight_bit {
                        self.convert_8_bit_row(row, planar_yuv, red, green, blue);
                    } else {
                        self.convert_10_bit_row(row, planar_yuv, red, green, blue);
                    }
                    write_words(green_row, green);
                    write_words(blue_row, blue);
                    write_words(red_row, red);
                    Ok(())
                },
            )
    }

    fn rent_reconstructed_avc(&self) -> Vec<u8> {
        match self.reconstructed_avc.lock() {
            Ok(mut buffer) => std::mem::take(&mut *buffer),
            Err(_) => Vec::new(),
        }
    }

    fn return_reconstructed_avc(&self, buffer: Vec<u8>) {
        if let Ok(mut kept) = self.reconstructed_avc.lock() {
            *kept = buffer;
        }
    }

    pub(crate) fn can_convert_packed_rgb24(&self) -> bool {
        !self.eight_bit && self.promoted_avc_frame_bytes == 0 && !self.filter_avc
    }

    /// Converts one 10-bit frame to packed 8-bit R, G, B: the high bytes of what [`Self::convert`] gives.
    ///
    /// # Errors
    /// [`Error::InvalidOperation`] when [`Self::can_convert_packed_rgb24`] is false;
    /// [`Error::Argument`] for a buffer of the wrong length; [`Error::Cancelled`].
    pub(crate) fn convert_packed_rgb24(&self, planar_yuv: &[u8], rgb24: &mut [u8]) -> Result<()> {
        if !self.can_convert_packed_rgb24() {
            return Err(Error::InvalidOperation("Direct RGB24 conversion requires a 10-bit source.".to_string()));
        }
        if planar_yuv.len() != self.source_frame_bytes {
            return Err(Error::Argument("Unexpected planar YUV frame length. (Parameter 'planarYuv')".to_string()));
        }
        if rgb24.len() != self.luma_samples * RGB_CHANNELS {
            return Err(Error::Argument(
                "Expected a separate RGB24 frame of the correct size. (Parameter 'rgb24')".to_string(),
            ));
        }

        throw_if_cancellation_requested(&self.cancellation_token)?;
        // Keep the intermediate colour planes to one row per worker.
        let width = self.width;
        rgb24.par_chunks_mut(width * RGB_CHANNELS).enumerate().try_for_each_init(
            || vec![0_u16; width * RGB_CHANNELS],
            |channels, (row, output)| {
                throw_if_cancellation_requested(&self.cancellation_token)?;
                let (red, rest) = channels.split_at_mut(width);
                let (green, blue) = rest.split_at_mut(width);
                self.convert_10_bit_row(row, planar_yuv, red, green, blue);
                for (column, pixel) in output.chunks_exact_mut(RGB_CHANNELS).enumerate() {
                    pixel[0] = (red[column] >> 8) as u8;
                    pixel[1] = (green[column] >> 8) as u8;
                    pixel[2] = (blue[column] >> 8) as u8;
                }
                Ok(())
            },
        )
    }

    fn convert_8_bit_row(&self, row: usize, source: &[u8], red: &mut [u16], green: &mut [u16], blue: &mut [u16]) {
        const LUMA_GAIN: f64 = 256.0 / 220.0;
        const CHROMA_GAIN: f64 = 256.0 / 224.0;
        let (width, chroma_width, luma_samples) = (self.width, self.chroma_width, self.luma_samples);
        let chroma_row = row / 2;
        let adjacent_row = if (row & 1) == 0 { chroma_row.saturating_sub(1) } else { chroma_row + 1 };
        let adjacent_row = adjacent_row.min(self.chroma_height - 1);
        let cr_start = luma_samples + chroma_width * self.chroma_height;
        let luma = &source[row * width..row * width + width];
        let cb = &source[luma_samples + chroma_row * chroma_width..][..chroma_width];
        let cr = &source[cr_start + chroma_row * chroma_width..][..chroma_width];
        let adjacent_cb = &source[luma_samples + adjacent_row * chroma_width..][..chroma_width];
        let adjacent_cr = &source[cr_start + adjacent_row * chroma_width..][..chroma_width];
        for c in 0..chroma_width {
            // The 8-bit converter reconstructs chroma vertically, sharing one sample across each horizontal pair.
            let cb_delta = f64::from(quarter_step(i32::from(cb[c]), i32::from(adjacent_cb[c])) - 128) * CHROMA_GAIN;
            let cr_delta = f64::from(quarter_step(i32::from(cr[c]), i32::from(adjacent_cr[c])) - 128) * CHROMA_GAIN;
            let red_delta = cr_delta * 1.5748;
            let green_delta = cb_delta * 0.1873 + cr_delta * 0.4681;
            let blue_delta = cb_delta * 1.8556;
            let first_x = c * CHROMA_WIDTH_DIVISOR;
            for x in first_x..first_x + CHROMA_WIDTH_DIVISOR {
                let y = f64::from(i32::from(luma[x]) - 16) * LUMA_GAIN;
                red[x] = pack_8_bit(y + red_delta);
                green[x] = pack_8_bit(y - green_delta);
                blue[x] = pack_8_bit(y + blue_delta);
            }
        }
    }

    /// `source` holds little-endian 16-bit samples.
    fn convert_10_bit_row(&self, row: usize, source: &[u8], red: &mut [u16], green: &mut [u16], blue: &mut [u16]) {
        let (width, chroma_width, luma_samples) = (self.width, self.chroma_width, self.luma_samples);
        let last_chroma_row = self.chroma_height - 1;
        let chroma_row = if self.chroma420 { row / 2 } else { row };
        let odd_row = (row & 1) != 0;
        // `chromaRow + direction`, `chromaRow + 2 * direction` and `chromaRow - direction`, each
        // clamped to the chroma rows; the direction is 1 on odd rows and -1 on even ones.
        let moved = |rows: usize, with_direction: bool| -> usize {
            let row = if odd_row == with_direction { chroma_row + rows } else { chroma_row.saturating_sub(rows) };
            row.min(last_chroma_row)
        };
        let toward = moved(1, true);
        let far_toward = moved(2, true);
        let away = moved(1, false);
        let cb_start = luma_samples;
        let cr_start = luma_samples + chroma_width * self.chroma_height;
        let luma_start = row * width;
        let luma = |x: usize| -> i32 { word(source, luma_start + x) & 1023 };
        let center_offset = chroma_row * chroma_width;
        let toward_offset = toward * chroma_width;
        let far_toward_offset = far_toward * chroma_width;
        let away_offset = away * chroma_width;
        let chroma420 = self.chroma420;
        let read_chroma = |plane_start: usize, c: usize| -> i32 {
            let center = word(source, plane_start + center_offset + c) & 1023;
            if !chroma420 {
                return center;
            }
            // Mirrored four-tap reconstruction to 4:2:2. Replicate the first and last chroma rows.
            let near = word(source, plane_start + toward_offset + c) & 1023;
            let far = word(source, plane_start + far_toward_offset + c) & 1023;
            let opposite = word(source, plane_start + away_offset + c) & 1023;
            ((111 * center + 29 * near - 3 * far - 9 * opposite + 64) >> 7).clamp(0, 1023)
        };

        if self.full_range {
            let mut current_cb = read_chroma(cb_start, 0);
            let mut current_cr = read_chroma(cr_start, 0);
            for c in 0..chroma_width {
                let next_cb = if c + 1 < chroma_width { read_chroma(cb_start, c + 1) } else { current_cb };
                let next_cr = if c + 1 < chroma_width { read_chroma(cr_start, c + 1) } else { current_cr };
                let x = c * CHROMA_WIDTH_DIVISOR;
                (red[x], green[x], blue[x]) = self.write_full_range_pixel(luma(x) as f32, current_cb, current_cr);
                // Native RGB24 shares chroma within each pair. RGB16 export averages neighbouring pairs on odd columns.
                if !self.share_full_range_chroma_pairs {
                    current_cb = (current_cb + next_cb) >> 1;
                    current_cr = (current_cr + next_cr) >> 1;
                }
                (red[x + 1], green[x + 1], blue[x + 1]) =
                    self.write_full_range_pixel(luma(x + 1) as f32, current_cb, current_cr);
                current_cb = next_cb;
                current_cr = next_cr;
            }
            return;
        }

        for c in 0..chroma_width {
            let cb_code = read_chroma(cb_start, c);
            let cr_code = read_chroma(cr_start, c);
            let cb_delta = CHROMA10[cb_code as usize] as f32;
            let cr_delta = CHROMA10[cr_code as usize] as f32;
            let red_delta = cr_delta * self.red_from_cr;
            let green_cb_delta = cb_delta * self.green_from_cb;
            let green_cr_delta = cr_delta * self.green_from_cr;
            let blue_delta = cb_delta * self.blue_from_cb;
            let first_x = c * CHROMA_WIDTH_DIVISOR;
            for x in first_x..first_x + CHROMA_WIDTH_DIVISOR {
                let y = LUMA10[luma(x) as usize] as f32;
                red[x] = pack_10_bit(y + red_delta);
                green[x] = pack_10_bit(y - green_cb_delta - green_cr_delta);
                blue[x] = pack_10_bit(y + blue_delta);
            }
        }
    }

    /// Red, green and blue of one full-range pixel.
    #[inline]
    fn write_full_range_pixel(&self, y: f32, cb_code: i32, cr_code: i32) -> (u16, u16, u16) {
        let cb = (cb_code - 512) as f32;
        let cr = (cr_code - 512) as f32;
        (
            self.pack_full_range(y + cr * self.red_from_cr),
            self.pack_full_range(y - cb * self.green_from_cb - cr * self.green_from_cr),
            self.pack_full_range(y + cb * self.blue_from_cb),
        )
    }

    #[inline]
    fn pack_full_range(&self, value: f32) -> u16 {
        if self.twelve_bit_log_input {
            (((4.0_f32 * value).round_ties_even() as i32).clamp(0, 4095) << 4) as u16
        } else {
            pack_10_bit(value)
        }
    }
}

#[inline]
fn quarter_step(center: i32, adjacent: i32) -> i32 {
    let value = 3 * center + adjacent;
    (value + 1 + ((value >> 2) & 1)) >> 2
}

#[inline]
fn pack_8_bit(value: f64) -> u16 {
    ((value.round_ties_even() as i32).clamp(0, i32::from(u8::MAX)) << 8) as u16
}

#[inline]
fn pack_10_bit(value: f32) -> u16 {
    ((value.round_ties_even() as i32).clamp(0, 1023) << 6) as u16
}

/// The little-endian 16-bit sample `index` of a frame.
#[inline]
fn word(samples: &[u8], index: usize) -> i32 {
    i32::from(u16::from_le_bytes([samples[index * WORD_BYTES], samples[index * WORD_BYTES + 1]]))
}

fn write_words(destination: &mut [u8], words: &[u16]) {
    for (bytes, word) in destination.chunks_exact_mut(WORD_BYTES).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
}

const fn build_10_bit_levels(span: i32, center: i32) -> [i32; 1024] {
    let mut levels = [0; 1024];
    let mut code = 0;
    while code < 1024 {
        let level = ((code - 64) * 1023 + span / 2) / span;
        let clamped = if level < 0 {
            0
        } else if level > 1023 {
            1023
        } else {
            level
        };
        levels[code as usize] = clamped - center;
        code += 1;
    }
    levels
}

#[cfg(test)]
mod oracle_tests {
    use sha2::{Digest, Sha256};

    use super::super::r5c_avc_vertical_filter::oracle_support::{assert_same, folder, read, read_i32, Lcg};
    use super::*;
    use crate::api::Rational;
    use crate::TimeSpan;

    fn clip(codec: &str, format: &str, bit_depth: i32, width: i32, height: i32, colour: &str) -> MediaInfo {
        let source = MediaInfo {
            path: "clip.mp4".to_string(),
            width,
            height,
            frame_rate: Rational::new(60000, 1001),
            duration: TimeSpan::from_seconds(1.0),
            video_codec: codec.to_string(),
            pixel_format: format.to_string(),
            bit_depth,
            color_range: Some("tv".to_string()),
            color_matrix: Some("bt709".to_string()),
            color_primaries: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            has_audio: false,
            ..MediaInfo::default()
        };
        let text = |value: &str| Some(value.to_string());
        match colour {
            "sdr" => source,
            "pq" => MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                color_transfer: text("smpte2084"),
                ..source
            },
            "hlg" => MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                color_transfer: text("arib-std-b67"),
                ..source
            },
            "log3" => MediaInfo {
                color_range: text("pc"),
                color_primaries: None,
                color_transfer: None,
                has_recorded_canon_log3: true,
                ..source
            },
            "log3cinema" => MediaInfo {
                color_range: text("pc"),
                color_primaries: None,
                color_transfer: None,
                has_recorded_canon_log3: true,
                has_recorded_canon_log3_cinema_gamut: true,
                ..source
            },
            "log3bt709" => MediaInfo {
                color_range: text("pc"),
                color_primaries: text("bt709"),
                color_transfer: None,
                has_recorded_canon_log3: true,
                recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt709),
                ..source
            },
            "log3bt2020" => MediaInfo {
                color_range: text("pc"),
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                color_transfer: None,
                has_recorded_canon_log3: true,
                recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt2020),
                ..source
            },
            other => panic!("unknown colour {other}"),
        }
    }

    /// Runs the cases in the order of the oracle (the seed counts up with each case).
    struct Cases {
        folder: std::path::PathBuf,
        seed: u32,
        names: Vec<String>,
        words: usize,
    }

    impl Cases {
        #[allow(clippy::too_many_arguments)]
        fn run(
            &mut self,
            codec: &str,
            format: &str,
            bit_depth: i32,
            width: i32,
            height: i32,
            colour: &str,
            promote: bool,
            preview: bool,
            twelve: bool,
            hash_only: bool,
            skip: bool,
        ) {
            let name = format!(
                "convert_{codec}_{format}_{width}x{height}_{colour}_{}{}{}",
                u8::from(promote),
                u8::from(preview),
                u8::from(twelve)
            );
            let seed = self.seed;
            self.seed += 1;
            self.names.push(name.clone());
            if skip {
                return;
            }

            let source = clip(codec, format, bit_depth, width, height, colour);
            let converter = R5CMp4RgbConverter::try_create(
                &source,
                &ColorTransform::none(),
                &CancellationToken::none(),
                promote,
                preview,
                twelve,
            )
            .unwrap_or_else(|| panic!("{name}: no converter"));
            let properties = [
                converter.source_frame_bytes() as i32,
                converter.destination_frame_bytes() as i32,
                converter.matrix_coefficients(),
                i32::from(converter.is_full_range()),
                i32::from(converter.uses_bt2020()),
                i32::from(converter.can_convert_packed_rgb24()),
            ];
            assert_eq!(read_i32(&self.folder, &format!("{name}_properties")), properties, "{name}: properties");

            let input = Lcg::new(seed).bytes(converter.source_frame_bytes());
            let mut output = vec![0_u8; converter.destination_frame_bytes()];
            converter.convert(&input, &mut output).unwrap();
            self.compare(&name, &output, hash_only);
            // A second frame through the same converter (and its kept buffer) gives the same picture.
            if hash_only {
                let mut again = vec![0_u8; converter.destination_frame_bytes()];
                converter.convert(&input, &mut again).unwrap();
                assert!(output == again, "{name}: second frame");
            }

            if converter.can_convert_packed_rgb24() {
                let mut packed = vec![0_u8; (width * height * 3) as usize];
                converter.convert_packed_rgb24(&input, &mut packed).unwrap();
                self.compare(&format!("{name}_rgb24"), &packed, hash_only);
            }
        }

        fn compare(&mut self, name: &str, output: &[u8], hash_only: bool) {
            let expected = read(&self.folder, name);
            if hash_only {
                assert_same(name, &expected, Sha256::digest(output).as_slice());
            } else {
                assert_same(name, &expected, output);
            }
            self.words += output.len() / 2;
        }
    }

    fn run_all(test_name: &str, small: bool, large: bool) {
        let Some(folder) = folder(test_name) else {
            return;
        };
        let listed = std::fs::read_to_string(folder.join("converter_cases.txt")).unwrap();
        let mut cases = Cases { folder, seed: 4000, names: Vec::new(), words: 0 };
        let even_sizes = [(64, 8), (70, 6), (38, 4)];
        let sizes422 = [(64, 8), (70, 6), (38, 4), (22, 3)];
        for (width, height) in even_sizes {
            cases.run("h264", "yuv420p", 8, width, height, "sdr", false, false, false, false, !small);
        }
        for colour in ["sdr", "pq", "hlg"] {
            for (width, height) in even_sizes {
                cases.run("hevc", "yuv420p10le", 10, width, height, colour, false, false, false, false, !small);
            }
            for (width, height) in sizes422 {
                cases.run("hevc", "yuv422p10le", 10, width, height, colour, false, false, false, false, !small);
            }
        }
        for colour in ["log3", "log3cinema", "log3bt709", "log3bt2020"] {
            for (preview, twelve) in [(false, false), (true, false), (false, true), (true, true)] {
                for (width, height) in even_sizes {
                    cases.run("hevc", "yuv420p10le", 10, width, height, colour, false, preview, twelve, false, !small);
                }
                for (width, height) in sizes422 {
                    cases.run("hevc", "yuv422p10le", 10, width, height, colour, false, preview, twelve, false, !small);
                }
            }
        }
        // The native AVC profiles need the camera's frame sizes: their outputs are compared by SHA-256.
        cases.run("h264", "yuv420p", 8, 3840, 2160, "sdr", false, false, false, true, !large);
        cases.run("h264", "yuv420p", 8, 4096, 2160, "sdr", true, false, false, true, !large);
        cases.run("h264", "yuv420p", 8, 3840, 2160, "pq", false, false, false, true, !large);
        cases.run("h264", "yuv420p", 8, 4096, 2160, "hlg", true, false, false, true, !large);
        cases.run("h264", "yuvj420p", 8, 3840, 2160, "log3cinema", false, false, false, true, !large);
        cases.run("h264", "yuvj420p", 8, 3840, 2160, "log3cinema", true, true, true, true, !large);
        cases.run("h264", "yuv420p", 8, 4096, 2160, "log3cinema", false, true, false, true, !large);
        cases.run("h264", "yuv420p", 8, 4096, 2160, "log3cinema", false, false, true, true, !large);

        let listed: Vec<&str> = listed.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
        assert_eq!(listed, cases.names, "the case list of the oracle");
        println!("{test_name}: {} cases, {} words compared", cases.names.len(), cases.words);
    }

    #[test]
    fn small_frames_of_every_layout_match_the_csharp_output() {
        run_all("small_frames_of_every_layout_match_the_csharp_output", true, false);
    }

    #[test]
    fn native_avc_frames_match_the_csharp_output() {
        run_all("native_avc_frames_match_the_csharp_output", false, true);
    }
}
