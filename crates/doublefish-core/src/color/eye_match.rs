//! Match the viewer's right eye to the left. A clip gets one set of gains:
//! changes in the subject, depth or lighting must never make the two eyes flicker.

use rayon::prelude::*;

/// Multipliers in the projected image's full-range RGB signal space, in R, G, B order.
/// The common component corrects brightness and the differences correct colour casts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeMatch {
    gains: [f32; 3],
}

impl EyeMatch {
    /// Validate both estimated gains and values read from saved edits. Large differences
    /// between the two lenses suggest unreliable matches. Decline to correct those.
    pub fn new(gains: [f32; 3]) -> Option<Self> {
        const LIMIT: f32 = 1.5;
        if !gains.iter().all(|gain| (1.0 / LIMIT..=LIMIT).contains(gain)) {
            return None;
        }
        let min = gains.into_iter().fold(f32::INFINITY, f32::min);
        let max = gains.into_iter().fold(0.0, f32::max);
        (max <= min * LIMIT).then_some(Self { gains })
    }

    pub fn gains(self) -> [f32; 3] {
        self.gains
    }

    /// Apply to just the right-eye pixels of one row, preserving black and rounding to
    /// nearest. The float-to-byte conversion saturates at the top of the signal range.
    pub fn apply_rgb24(self, pixels: &mut [u8]) {
        if self.gains == [1.0; 3] {
            return;
        }
        for pixel in pixels.chunks_exact_mut(3) {
            for (value, gain) in pixel.iter_mut().zip(self.gains) {
                *value = (f32::from(*value) * gain + 0.5) as u8;
            }
        }
    }

    /// Apply to packed, projected side-by-side RGB24. Width includes both eyes.
    pub fn apply_stereo_rgb24(self, pixels: &mut [u8], width: usize) {
        let Some(stride) = width.checked_mul(3) else { return };
        if self.gains == [1.0; 3] || stride == 0 || !width.is_multiple_of(2) || !pixels.len().is_multiple_of(stride) {
            return;
        }
        let apply = |row: &mut [u8]| self.apply_rgb24(&mut row[stride / 2..]);
        if pixels.len() >= 3 * 512 * 512 {
            pixels.par_chunks_mut(stride).with_min_len(8).for_each(apply);
        } else {
            pixels.chunks_exact_mut(stride).for_each(apply);
        }
    }
}

#[cfg(feature = "corrections")]
mod estimator;
#[cfg(feature = "corrections")]
pub use estimator::EyeMatchEstimator;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_gains_cannot_inject_invalid_values_or_extreme_colour_casts() {
        for gain in [f32::NAN, f32::INFINITY, 0.0, 0.5, 1.51] {
            assert!(EyeMatch::new([1.0, gain, 1.0]).is_none());
        }
        assert!(EyeMatch::new([1.4, 1.0, 0.75]).is_none());
    }

    #[test]
    fn applies_to_only_the_projected_right_eye_on_every_row() {
        let correction = EyeMatch::new([1.2, 1.0, 0.8]).unwrap();
        let mut pixels = [17, 26, 31, 220, 25, 16, 43, 52, 94, 29, 0, 125];
        correction.apply_stereo_rgb24(&mut pixels, 2);
        assert_eq!(pixels, [17, 26, 31, 255, 25, 13, 43, 52, 94, 35, 0, 100]);
    }

    #[test]
    fn invalid_packing_does_not_change_the_image() {
        let correction = EyeMatch::new([0.8; 3]).unwrap();
        let mut pixels = [70; 12];
        for width in [0, 1, 3, 6, usize::MAX] {
            correction.apply_stereo_rgb24(&mut pixels, width);
            assert_eq!(pixels, [70; 12]);
        }
    }
}
