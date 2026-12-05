//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Frames.cs.

use std::sync::Arc;

use crate::error::{argument, out_of_range, ProviderError, StabilizerError};

/// A single-channel linear-light picture of ONE eye at the working size, plus where it sits in the
/// full-resolution source frame. Working pixel (xw, yw) covers the source coordinate
/// `xs = origin_x + (xw + 0.5) * scale - 0.5` (same for y), which is exact for an integer box shrink.
#[derive(Clone, Debug, PartialEq)]
pub struct LumaImage {
    pub width: i32,
    pub height: i32,

    /// Row-major, linear light, black subtracted, any positive scale (the analysis normalises the level itself).
    /// Do not clamp at zero and do not filter: samples that the noise takes below zero are part of the noise
    /// measurement and of the pre-blur (README section 2a); behind the pedestal a negative value counts as 0.
    pub pixels: Vec<f32>,

    /// Source-frame pixel index of the first source column / row this image covers.
    pub origin_x: f64,
    pub origin_y: f64,

    /// Source pixels per working pixel (the integer shrink factor, 2 for an 8192x4320 frame).
    pub scale: f64,
}

impl LumaImage {
    pub fn new(
        width: i32,
        height: i32,
        pixels: Vec<f32>,
        origin_x: f64,
        origin_y: f64,
        scale: f64,
    ) -> Result<LumaImage, StabilizerError> {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if width <= 0
            || height <= 0
            || (pixels.len() as i64) < width as i64 * height as i64
            || !(scale > 0.0)
        {
            return argument("Invalid luma image geometry.");
        }

        Ok(LumaImage {
            width,
            height,
            pixels,
            origin_x,
            origin_y,
            scale,
        })
    }

    pub fn to_source_x(&self, xw: f64) -> f64 {
        self.origin_x + (xw + 0.5) * self.scale - 0.5
    }

    pub fn to_source_y(&self, yw: f64) -> f64 {
        self.origin_y + (yw + 0.5) * self.scale - 0.5
    }

    pub fn from_source_x(&self, xs: f64) -> f64 {
        (xs + 0.5 - self.origin_x) / self.scale - 0.5
    }

    pub fn from_source_y(&self, ys: f64) -> f64 {
        (ys + 0.5 - self.origin_y) / self.scale - 0.5
    }

    pub(crate) fn geometry(&self) -> ImageGeometry {
        ImageGeometry {
            origin_x: self.origin_x,
            origin_y: self.origin_y,
            scale: self.scale,
        }
    }
}

/// Placement of a working image in the source frame, without the pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ImageGeometry {
    pub origin_x: f64,
    pub origin_y: f64,
    pub scale: f64,
}

// The names are the C# ones (FromSourceX / FromSourceY): from a source coordinate, not a constructor.
#[allow(clippy::wrong_self_convention)]
impl ImageGeometry {
    pub fn from_source_x(&self, xs: f64) -> f64 {
        (xs + 0.5 - self.origin_x) / self.scale - 0.5
    }

    pub fn from_source_y(&self, ys: f64) -> f64 {
        (ys + 0.5 - self.origin_y) / self.scale - 0.5
    }
}

/// Both eyes of one source frame at the working size. Cloning shares the pictures.
#[derive(Clone, Debug, PartialEq)]
pub struct StereoLumaFrame {
    pub left: Arc<LumaImage>,
    pub right: Arc<LumaImage>,
}

impl StereoLumaFrame {
    pub fn new(left: LumaImage, right: LumaImage) -> StereoLumaFrame {
        StereoLumaFrame {
            left: Arc::new(left),
            right: Arc::new(right),
        }
    }
}

/// Supplies frame `frame_index` (0-based source frame) as linear-light luma of both eyes, shrunk so
/// that the frame height is `working_height` lines. The caller owns decoding. Called concurrently
/// from several threads, each index exactly once per analysis. Return `Ok(None)` for a frame that
/// cannot be decoded: that frame gets zero motion (note 05, 4.4). An `Err` ends the analysis and is
/// passed on unchanged (the C# provider throwing). [`luma_frames`] converts float or 16-bit full frames.
pub type FrameProvider<'a> =
    dyn Fn(i32, i32) -> Result<Option<StereoLumaFrame>, ProviderError> + Sync + 'a;

/// Helpers that turn a decoded side-by-side frame into a [`StereoLumaFrame`] (C# `LumaFrames`).
pub mod luma_frames {
    use super::*;

    /// The working height the reference uses: frame height / floor(frame height / base height) (note 05, 4.2).
    /// The C# default of `base_height` is 2160.
    pub fn working_height(source_height: i32, base_height: i32) -> i32 {
        source_height / shrink_factor(source_height, base_height)
    }

    /// Integer shrink factor floor(height / base_height), at least 1 (note 05, 4.2).
    pub fn shrink_factor(source_height: i32, base_height: i32) -> i32 {
        (source_height / base_height.max(1)).max(1)
    }

    /// Splits a full side-by-side frame of float linear luma into the two eyes and box-shrinks it by the
    /// integer factor `height / working_height`. Left eye = right half of the frame (note 03 1.2)
    /// unless `left_eye_on_right_half` is false (C# default: true).
    pub fn from_full_frame(
        pixels: &[f32],
        width: i32,
        height: i32,
        working_height: i32,
        left_eye_on_right_half: bool,
    ) -> Result<StereoLumaFrame, StabilizerError> {
        let (s, ew, eh) = geometry(pixels.len(), width, height, working_height)?;
        let (su, ewu, ehu, wu) = (s as usize, ew as usize, eh as usize, width as usize);
        let mut first = vec![0f32; ewu * ehu];
        let mut second = vec![0f32; ewu * ehu];
        let norm = 1f32 / (s * s) as f32;
        let half = wu / 2;
        for y in 0..ehu {
            for eye in 0..2usize {
                let target = if eye == 0 { &mut first } else { &mut second };
                let x0 = eye * half;
                let o = y * ewu;
                if s == 1 {
                    target[o..o + ewu].copy_from_slice(&pixels[y * wu + x0..y * wu + x0 + ewu]);
                    continue;
                }

                for x in 0..ewu {
                    let mut sum = 0f32;
                    for dy in 0..su {
                        let start = (y * su + dy) * wu + x0 + x * su;
                        for value in &pixels[start..start + su] {
                            sum += *value;
                        }
                    }

                    target[o + x] = sum * norm;
                }
            }
        }

        wrap(
            first,
            second,
            ew,
            eh,
            s,
            half as i32,
            left_eye_on_right_half,
        )
    }

    /// Same as [`from_full_frame`] for 16-bit linear luma.
    pub fn from_full_frame_u16(
        pixels: &[u16],
        width: i32,
        height: i32,
        working_height: i32,
        left_eye_on_right_half: bool,
    ) -> Result<StereoLumaFrame, StabilizerError> {
        let (s, ew, eh) = geometry(pixels.len(), width, height, working_height)?;
        let (su, ewu, ehu, wu) = (s as usize, ew as usize, eh as usize, width as usize);
        let mut first = vec![0f32; ewu * ehu];
        let mut second = vec![0f32; ewu * ehu];
        let norm = 1f32 / (s * s) as f32;
        let half = wu / 2;
        for y in 0..ehu {
            for eye in 0..2usize {
                let target = if eye == 0 { &mut first } else { &mut second };
                let x0 = eye * half;
                let o = y * ewu;
                for x in 0..ewu {
                    let mut sum = 0u32;
                    for dy in 0..su {
                        let start = (y * su + dy) * wu + x0 + x * su;
                        for value in &pixels[start..start + su] {
                            sum = sum.wrapping_add(*value as u32);
                        }
                    }

                    target[o + x] = sum as f32 * norm;
                }
            }
        }

        wrap(
            first,
            second,
            ew,
            eh,
            s,
            half as i32,
            left_eye_on_right_half,
        )
    }

    /// Wraps a side-by-side picture that ALREADY has the working size (for example one luma value per 2 x 2
    /// sensor cell of an 8192 x 4320 RAW frame: 4096 x 2160) and splits it into the two eyes. No shrinking and no
    /// filtering is done; each working pixel must cover `source_height / height` source pixels in both
    /// directions, as an integer box shrink would. `source_width` x `source_height` is the full-resolution frame
    /// the lens data refers to.
    pub fn from_working_picture(
        pixels: &[f32],
        width: i32,
        height: i32,
        source_width: i32,
        source_height: i32,
        left_eye_on_right_half: bool,
    ) -> Result<StereoLumaFrame, StabilizerError> {
        let scale = working_scale(width, height, source_width, source_height)?;
        if (pixels.len() as i64) < width as i64 * height as i64 {
            return argument("The picture must have width * height samples. (Parameter 'pixels')");
        }

        let (w, h) = (width as usize, height as usize);
        let ew = w / 2;
        let mut first = vec![0f32; ew * h];
        let mut second = vec![0f32; ew * h];
        for y in 0..h {
            first[y * ew..(y + 1) * ew].copy_from_slice(&pixels[y * w..y * w + ew]);
            second[y * ew..(y + 1) * ew].copy_from_slice(&pixels[y * w + ew..y * w + 2 * ew]);
        }

        wrap(
            first,
            second,
            ew as i32,
            height,
            scale,
            source_width / 2,
            left_eye_on_right_half,
        )
    }

    /// Wraps two eye pictures that already have the working size (`eye_width` x `height` each) without copying
    /// them. `frame_left_half` is the picture of the LEFT half of the side-by-side frame, `frame_right_half`
    /// that of the right half; the left eye is the right half (note 03 1.2) unless `left_eye_on_right_half` is
    /// false.
    pub fn from_working_eyes(
        frame_left_half: Vec<f32>,
        frame_right_half: Vec<f32>,
        eye_width: i32,
        height: i32,
        source_width: i32,
        source_height: i32,
        left_eye_on_right_half: bool,
    ) -> Result<StereoLumaFrame, StabilizerError> {
        let pair_width = eye_width.checked_mul(2).ok_or_else(|| {
            StabilizerError::Overflow("Arithmetic operation resulted in an overflow.".to_string())
        })?;
        let scale = working_scale(pair_width, height, source_width, source_height)?;
        wrap(
            frame_left_half,
            frame_right_half,
            eye_width,
            height,
            scale,
            source_width / 2,
            left_eye_on_right_half,
        )
    }

    fn working_scale(
        width: i32,
        height: i32,
        source_width: i32,
        source_height: i32,
    ) -> Result<i32, StabilizerError> {
        if width <= 0
            || height <= 0
            || (width & 1) != 0
            || source_width <= 0
            || source_height <= 0
            || (source_width & 1) != 0
        {
            return argument("The working picture and the source frame must have positive sizes and even widths.");
        }

        let scale = source_height / height;
        if scale < 1
            || scale.wrapping_mul(height) != source_height
            || scale.wrapping_mul(width) != source_width
        {
            return argument(format!(
                "A {width}x{height} working picture is not an integer reduction of the {source_width}x{source_height} source frame."
            ));
        }

        Ok(scale)
    }

    fn geometry(
        length: usize,
        width: i32,
        height: i32,
        working_height: i32,
    ) -> Result<(i32, i32, i32), StabilizerError> {
        if width <= 0
            || height <= 0
            || (width & 1) != 0
            || (length as i64) < width as i64 * height as i64
        {
            return argument("The frame must have an even width and width * height samples.");
        }

        if working_height <= 0 || working_height > height {
            return out_of_range("Specified argument was out of the range of valid values. (Parameter 'workingHeight')");
        }

        let s = (height / working_height).max(1);
        Ok((s, width / 2 / s, height / s))
    }

    fn wrap(
        first_half: Vec<f32>,
        second_half: Vec<f32>,
        ew: i32,
        eh: i32,
        s: i32,
        half: i32,
        left_eye_on_right_half: bool,
    ) -> Result<StereoLumaFrame, StabilizerError> {
        let a = LumaImage::new(ew, eh, first_half, 0.0, 0.0, s as f64)?;
        let b = LumaImage::new(ew, eh, second_half, half as f64, 0.0, s as f64)?;
        Ok(if left_eye_on_right_half {
            StereoLumaFrame::new(b, a)
        } else {
            StereoLumaFrame::new(a, b)
        })
    }
}
