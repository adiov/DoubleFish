//! Port of src/DoubleFish.Core/Color/R5CMp4ViewAssist.cs.
//!
//! Evaluates the generated display response on reconstructed R5 C MP4 pictures.
//!
//! The C# `ApplyInPlace` runs `ApplyVectorRow` (AVX2) on the columns below
//! `width - width % 8` and scalar code on the rest. Both give the same words for every input of
//! the five instances, so the scalar code is ported once:
//! - `ReadLinearCodes` shifts the words right, widens them and gathers from the decode table: the
//!   scalar `decode[word >> inputShift]`.
//! - The matrix rows are `Vector256<float>` products and sums in the order of the scalar
//!   expression, `(m1 * r + m2 * g) + m3 * b`, in single precision without fused multiply-add.
//! - `Avx.Max(linear, 0)` then `Avx.Min(.., last)` is the scalar `Math.Clamp` for every number;
//!   they differ only for not-a-number (the vector code gives 0, the scalar clamp keeps it and the
//!   cast to `int` then gives 0 too) and for -0 (+0 against -0, both index 0). The tables and
//!   matrices are finite, so neither a not-a-number nor an infinity can arise anyway.
//! - `RoundToNearestInteger` is `MathF.Round` (halves to even); the truncating conversion that
//!   follows it is exact.
//! - The shifts are logical on values in 0..=4095, and `PackUnsignedSaturate` never saturates:
//!   the tone tables lie in 0..=1, so the largest packed words are 4095 << 4 and 1023 << 6.

use std::borrow::Cow;
use std::sync::OnceLock;

use rayon::prelude::*;

use super::matrix3x3::Matrix3x3;
use super::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use super::{numeric, r5c_hdr_display_response, r5c_log3_display_response};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{BuiltInColorTransform, CanonLog3Mp4Gamut, ColorTransform, ColorTransformKind, MediaInfo};
use crate::CancellationToken;

const BT2020_TO_BT709: Matrix3x3 =
    Matrix3x3::new(1.660522, -0.587646, -0.072876, -0.124512, 1.132935, -0.008301, -0.018188, -0.100586, 1.118774);
const CINEMA_TO_BT709: Matrix3x3 =
    Matrix3x3::new(1.9238, -0.7987, -0.1251, -0.2043, 1.4958, -0.2916, -0.0237, -0.4202, 1.4438);
static PQ: OnceLock<R5CMp4ViewAssist> = OnceLock::new();
static HLG: OnceLock<R5CMp4ViewAssist> = OnceLock::new();
static CINEMA_LOG3: OnceLock<R5CMp4ViewAssist> = OnceLock::new();
static BT709_LOG3: OnceLock<R5CMp4ViewAssist> = OnceLock::new();
static BT2020_LOG3: OnceLock<R5CMp4ViewAssist> = OnceLock::new();

/// `sizeof(ushort)`.
const WORD_BYTES: usize = 2;

pub(crate) struct R5CMp4ViewAssist {
    decode: Cow<'static, [f32]>,
    tone: &'static [f32],
    gamut: Matrix3x3,
    display_maximum: i32,
    display_shift: i32,
    input_shift: i32,
}

impl R5CMp4ViewAssist {
    fn new(decode: Cow<'static, [f32]>, tone: &'static [f32], gamut: Matrix3x3, is_log3: bool) -> R5CMp4ViewAssist {
        R5CMp4ViewAssist {
            decode,
            tone,
            gamut,
            display_maximum: if is_log3 { 4095 } else { 1023 },
            display_shift: if is_log3 { 4 } else { 2 },
            input_shift: if is_log3 { 4 } else { 6 },
        }
    }

    /// The caller verifies the camera and RF 5.2mm lens before using this response.
    pub(crate) fn try_create(source: &MediaInfo, color: Option<&ColorTransform>) -> Option<&'static R5CMp4ViewAssist> {
        let codec = source.video_codec.as_str();
        let format = source.pixel_format.as_str();
        let range = source.color_range.as_deref();
        let matrix = source.color_matrix.as_deref();
        let primaries = source.color_primaries.as_deref();
        let transfer = source.color_transfer.as_deref();
        let avc = codec == "h264"
            && source.bit_depth == 8
            && matches!(source.width, 3840 | 4096)
            && source.height == 2160
            && matches!(format, "yuv420p" | "yuvj420p");
        let hevc = source.has_standard_r5c_mp4_dimensions()
            && codec == "hevc"
            && source.bit_depth == 10
            && matches!(format, "yuv420p10le" | "yuv422p10le");
        let color = color.filter(|color| color.kind == ColorTransformKind::BuiltIn)?;
        if source.is_still_image || !(avc || hevc) {
            return None;
        }

        let hdr = range == Some("tv")
            && matrix == Some("bt2020nc")
            && primaries == Some("bt2020")
            && !source.has_recorded_canon_log3
            && (hevc || format == "yuv420p");
        match color.built_in {
            BuiltInColorTransform::Bt2020PqToRec709 if hdr && transfer == Some("smpte2084") => {
                Some(PQ.get_or_init(|| R5CMp4ViewAssist::create_hdr(BuiltInColorTransform::Bt2020PqToRec709)))
            }
            BuiltInColorTransform::Bt2020HlgToRec709 if hdr && transfer == Some("arib-std-b67") => {
                Some(HLG.get_or_init(|| R5CMp4ViewAssist::create_hdr(BuiltInColorTransform::Bt2020HlgToRec709)))
            }
            BuiltInColorTransform::CanonLog3CinemaGamutViewAssist
                if range == Some("pc")
                    && matrix == Some("bt709")
                    && primaries.is_none()
                    && transfer.is_none()
                    && source.has_recorded_canon_log3
                    && source.has_recorded_canon_log3_cinema_gamut =>
            {
                Some(CINEMA_LOG3.get_or_init(|| R5CMp4ViewAssist::create_log3(CINEMA_TO_BT709)))
            }
            BuiltInColorTransform::CanonLog3Rec709ViewAssist
                if hevc
                    && range == Some("pc")
                    && source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt709) =>
            {
                Some(BT709_LOG3.get_or_init(|| R5CMp4ViewAssist::create_log3(Matrix3x3::IDENTITY)))
            }
            BuiltInColorTransform::CanonLog3Rec2020ViewAssist
                if hevc
                    && range == Some("pc")
                    && source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt2020) =>
            {
                Some(BT2020_LOG3.get_or_init(|| R5CMp4ViewAssist::create_log3(BT2020_TO_BT709)))
            }
            _ => None,
        }
    }

    pub(crate) fn create_converter(
        &self,
        source: &MediaInfo,
        cancellation_token: &CancellationToken,
    ) -> Option<R5CMp4RgbConverter> {
        R5CMp4RgbConverter::try_create(
            source,
            &ColorTransform::none(),
            cancellation_token,
            true,
            true,
            self.input_shift == 4,
        )
    }

    /// The decode table, the display codes of the tone table (one byte per entry) and the nine
    /// matrix coefficients, row by row, followed by the scale of the input codes (4 for the
    /// 12-bit Log 3 codes, 1 otherwise).
    pub(crate) fn get_device_preview_response(&self) -> (&[f32], Vec<u8>, [f32; 10]) {
        // Use the same high-byte quantization as apply_in_place for display on the device.
        let display_codes = self
            .tone
            .iter()
            .map(|tone| (((tone * self.display_maximum as f32).round_ties_even() as i32) >> self.display_shift) as u8)
            .collect();
        let gamut = &self.gamut;
        let coefficients = [
            gamut.m11 as f32,
            gamut.m12 as f32,
            gamut.m13 as f32,
            gamut.m21 as f32,
            gamut.m22 as f32,
            gamut.m23 as f32,
            gamut.m31 as f32,
            gamut.m32 as f32,
            gamut.m33 as f32,
            if self.input_shift == 4 { 4.0 } else { 1.0 },
        ];
        (&self.decode, display_codes, coefficients)
    }

    /// The table that turns a code (the 16-bit word shifted right by [`Self::input_shift`]) into
    /// a 14-bit linear value. For the GPU side.
    pub fn decode_table(&self) -> &[f32] {
        &self.decode
    }

    /// The display response in 0..=1, indexed by the rounded and clamped linear value. For the GPU side.
    pub fn tone_table(&self) -> &[f32] {
        self.tone
    }

    /// The matrix from the recorded gamut to BT.709, row by row, in the single precision the
    /// frame loop uses. For the GPU side.
    pub fn gamut_coefficients(&self) -> [f32; 9] {
        let gamut = &self.gamut;
        [
            gamut.m11 as f32,
            gamut.m12 as f32,
            gamut.m13 as f32,
            gamut.m21 as f32,
            gamut.m22 as f32,
            gamut.m23 as f32,
            gamut.m31 as f32,
            gamut.m32 as f32,
            gamut.m33 as f32,
        ]
    }

    /// The largest display code: 4095 for Log 3, 1023 for HDR. For the GPU side.
    pub fn display_maximum(&self) -> i32 {
        self.display_maximum
    }

    /// How many low bits of the display code the 8-bit preview drops. For the GPU side.
    pub fn display_shift(&self) -> i32 {
        self.display_shift
    }

    /// How far a 16-bit input word is shifted right to index the decode table. For the GPU side.
    pub fn input_shift(&self) -> i32 {
        self.input_shift
    }

    /// Transforms planar little-endian G, B, R in place. Preview reads each word's high byte.
    ///
    /// The C# takes a `ParallelOptions`, of which only the cancellation token matters here; the
    /// C# default of `preserve_display_precision` is false.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a size that is not positive, [`Error::Overflow`] for a
    /// frame beyond the range of `int`, [`Error::Argument`] for a buffer of the wrong length;
    /// [`Error::Cancelled`].
    pub(crate) fn apply_in_place(
        &self,
        planar_gbr16: &mut [u8],
        width: i32,
        height: i32,
        cancellation_token: &CancellationToken,
        preserve_display_precision: bool,
    ) -> Result<()> {
        Error::throw_if_negative_or_zero(width, "width")?;
        Error::throw_if_negative_or_zero(height, "height")?;
        const CHANNELS: i32 = 3;
        let pixels = width.checked_mul(height).ok_or(Error::Overflow)?;
        let frame_bytes =
            pixels.checked_mul(CHANNELS).and_then(|words| words.checked_mul(WORD_BYTES as i32)).ok_or(Error::Overflow)?;
        if planar_gbr16.len() != frame_bytes as usize {
            return Err(Error::Argument("Unexpected planar RGB frame length. (Parameter 'planarGbr16')".to_string()));
        }

        let gamut = &self.gamut;
        let (m11, m12, m13) = (gamut.m11 as f32, gamut.m12 as f32, gamut.m13 as f32);
        let (m21, m22, m23) = (gamut.m21 as f32, gamut.m22 as f32, gamut.m23 as f32);
        let (m31, m32, m33) = (gamut.m31 as f32, gamut.m32 as f32, gamut.m33 as f32);
        let last = self.tone.len() as i32 - 1;
        let discard_shift = if preserve_display_precision { 0 } else { self.display_shift };
        let packing_shift = if preserve_display_precision { 8 - self.display_shift } else { 8 };
        let decode = &self.decode[..];
        let input_shift = self.input_shift;

        throw_if_cancellation_requested(cancellation_token)?;
        let plane_bytes = pixels as usize * WORD_BYTES;
        let row_bytes = width as usize * WORD_BYTES;
        let (green_plane, rest) = planar_gbr16.split_at_mut(plane_bytes);
        let (blue_plane, red_plane) = rest.split_at_mut(plane_bytes);
        green_plane
            .par_chunks_mut(row_bytes)
            .zip(blue_plane.par_chunks_mut(row_bytes))
            .zip(red_plane.par_chunks_mut(row_bytes))
            .try_for_each(|((green_row, blue_row), red_row)| {
                throw_if_cancellation_requested(cancellation_token)?;
                let pixels =
                    green_row.chunks_exact_mut(WORD_BYTES).zip(blue_row.chunks_exact_mut(WORD_BYTES)).zip(red_row.chunks_exact_mut(WORD_BYTES));
                for ((green, blue), red) in pixels {
                    let r = decode[usize::from(u16::from_le_bytes([red[0], red[1]]) >> input_shift)];
                    let g = decode[usize::from(u16::from_le_bytes([green[0], green[1]]) >> input_shift)];
                    let b = decode[usize::from(u16::from_le_bytes([blue[0], blue[1]]) >> input_shift)];
                    let packed_red = self.pack(m11 * r + m12 * g + m13 * b, last, discard_shift, packing_shift);
                    let packed_green = self.pack(m21 * r + m22 * g + m23 * b, last, discard_shift, packing_shift);
                    let packed_blue = self.pack(m31 * r + m32 * g + m33 * b, last, discard_shift, packing_shift);
                    red.copy_from_slice(&packed_red.to_le_bytes());
                    green.copy_from_slice(&packed_green.to_le_bytes());
                    blue.copy_from_slice(&packed_blue.to_le_bytes());
                }
                Ok(())
            })
    }

    #[inline]
    fn pack(&self, linear: f32, last: i32, discard_shift: i32, packing_shift: i32) -> u16 {
        // Round the 14-bit Rec.709 linear-light result before applying the display tone curve.
        let position = numeric::clamp_f32(linear, 0.0, last as f32).round_ties_even() as i32;
        let sample = self.tone[position as usize];
        ((((sample * self.display_maximum as f32).round_ties_even() as i32) >> discard_shift) << packing_shift) as u16
    }

    fn create_hdr(transform: BuiltInColorTransform) -> R5CMp4ViewAssist {
        // Only called with the two BT.2020 HDR transforms, which `build` accepts.
        let (decode, display) = match r5c_hdr_display_response::build(transform) {
            Ok(response) => response,
            Err(error) => panic!("{error}"),
        };
        R5CMp4ViewAssist::new(Cow::Owned(decode), display, BT2020_TO_BT709, false)
    }

    fn create_log3(gamut: Matrix3x3) -> R5CMp4ViewAssist {
        let (decode, display) = r5c_log3_display_response::get();
        R5CMp4ViewAssist::new(Cow::Borrowed(decode), display, gamut, true)
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_avc_vertical_filter::oracle_support::{assert_same, assert_same_f32, folder, read, read_f32, Lcg};
    use super::*;

    fn source(look: &str) -> MediaInfo {
        let text = |value: &str| Some(value.to_string());
        let hevc = MediaInfo {
            path: "clip.MP4".to_string(),
            width: 3840,
            height: 2160,
            video_codec: "hevc".to_string(),
            pixel_format: "yuv422p10le".to_string(),
            bit_depth: 10,
            color_range: text("tv"),
            color_matrix: text("bt709"),
            color_primaries: text("bt709"),
            color_transfer: text("bt709"),
            ..MediaInfo::default()
        };
        let log3 = MediaInfo {
            color_range: text("pc"),
            color_transfer: None,
            has_recorded_canon_log3: true,
            ..hevc.clone()
        };
        match look {
            "pq" => MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                color_transfer: text("smpte2084"),
                ..hevc
            },
            "hlg" => MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                color_transfer: text("arib-std-b67"),
                ..hevc
            },
            "cinema" => MediaInfo { color_primaries: None, has_recorded_canon_log3_cinema_gamut: true, ..log3 },
            "bt709" => MediaInfo { recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt709), ..log3 },
            "bt2020" => MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt2020),
                ..log3
            },
            other => panic!("unknown look {other}"),
        }
    }

    #[test]
    fn apply_in_place_matches_the_csharp_output_on_avx2_for_the_five_instances() {
        let Some(folder) = folder("apply_in_place_matches_the_csharp_output_on_avx2_for_the_five_instances") else {
            return;
        };
        let looks = [
            ("pq", BuiltInColorTransform::Bt2020PqToRec709),
            ("hlg", BuiltInColorTransform::Bt2020HlgToRec709),
            ("cinema", BuiltInColorTransform::CanonLog3CinemaGamutViewAssist),
            ("bt709", BuiltInColorTransform::CanonLog3Rec709ViewAssist),
            ("bt2020", BuiltInColorTransform::CanonLog3Rec2020ViewAssist),
        ];
        let mut seed = 5000;
        let mut words = 0;
        for (look, transform) in looks {
            let assist = R5CMp4ViewAssist::try_create(&source(look), Some(&ColorTransform::from_built_in(transform)))
                .unwrap_or_else(|| panic!("{look}: no view assist"));
            let (decode, tone, gamut) = assist.get_device_preview_response();
            assert_same_f32(look, &read_f32(&folder, &format!("assist_{look}_preview_decode")), decode);
            assert_same(look, &read(&folder, &format!("assist_{look}_preview_tone")), &tone);
            assert_same_f32(look, &read_f32(&folder, &format!("assist_{look}_preview_gamut")), &gamut);
            assert_eq!(gamut[..9], assist.gamut_coefficients());
            assert!(std::ptr::eq(decode, assist.decode_table()));
            assert_eq!(tone.len(), assist.tone_table().len());
            for (width, height) in [(64, 1), (70, 3), (37, 2), (8, 1), (7, 1), (129, 5)] {
                for preserve in [false, true] {
                    let mut frame = Lcg::new(seed).bytes(width * height * 6);
                    seed += 1;
                    assist
                        .apply_in_place(&mut frame, width as i32, height as i32, &CancellationToken::none(), preserve)
                        .unwrap();
                    let name = format!("assist_{look}_{width}x{height}_{}", u8::from(preserve));
                    assert_same(&name, &read(&folder, &name), &frame);
                    words += frame.len() / 2;
                }
            }
        }
        println!("apply_in_place: {words} words compared");
    }
}
