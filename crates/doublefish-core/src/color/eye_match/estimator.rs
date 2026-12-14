use super::EyeMatch;
use crate::corrections::stereo_comfort::{correspondences, Correspondence};

/// Estimate a single right-to-left correction from downscaled, uncorrected stereo projections.
/// A textured frame and a sparse one each contribute at most one vote. Only the candidate
/// gains are kept between calls, so the caller can release each image immediately.
#[derive(Default)]
pub struct EyeMatchEstimator {
    samples: usize,
    estimates: Vec<[f32; 3]>,
}

impl EyeMatchEstimator {
    /// Accept packed side-by-side RGB24, with the full width of both eyes. Returns whether
    /// this sample had enough consistent, well distributed details to contribute.
    pub fn add_frame(&mut self, rgb: &[u8], width: usize, height: usize) -> bool {
        self.samples += 1;
        if let Some(gains) = frame_estimate(rgb, width, height) {
            self.estimates.push(gains);
            return true;
        }
        false
    }

    /// Require a majority of *all* sampled frames to agree, including inconclusive ones
    /// in the denominator. One good sample is sufficient for a still or single-frame clip.
    pub fn finish(&self) -> Option<EyeMatch> {
        if self.estimates.len() <= self.samples / 2 {
            return None;
        }
        let gains = median(&self.estimates);
        let agreeing = self.estimates.iter().filter(|&&other| agrees(gains, other, 1.05)).count();
        if agreeing <= self.samples / 2 {
            return None;
        }
        // Avoid introducing a cast from fractions of a code value of measurement noise.
        EyeMatch::new(gains.map(|gain| if (gain - 1.0).abs() < 0.004 { 1.0 } else { gain }))
    }
}

fn median(estimates: &[[f32; 3]]) -> [f32; 3] {
    std::array::from_fn(|c| {
        let mut values: Vec<_> = estimates.iter().map(|g| g[c]).collect();
        values.sort_unstable_by(f32::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
    })
}

fn agrees(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
    a.into_iter().zip(b).all(|(x, y)| x.max(y) <= tolerance * x.min(y))
}

fn frame_estimate(rgb: &[u8], width: usize, height: usize) -> Option<[f32; 3]> {
    const MIN_MATCHES: usize = 8;
    let pairs = correspondences(width, height, rgb).ok()?;
    let mut positions = Vec::new();
    let mut estimates = Vec::new();
    for pair in pairs {
        if let Some(gains) = patch_gains(rgb, width, &pair) {
            positions.push(pair.left);
            estimates.push(gains);
        }
    }
    if estimates.len() < MIN_MATCHES {
        return None;
    }

    // Require a coherent majority and support in both directions. A single prominent
    // object near one lens edge is poor evidence of a clip-wide colour difference.
    let gains = median(&estimates);
    let mut count = 0;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (width, height, 0, 0);
    for (&candidate, (x, y)) in estimates.iter().zip(positions) {
        if agrees(gains, candidate, 1.08) {
            count += 1;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    let eye_width = width / 2;
    if count < MIN_MATCHES || count * 5 < estimates.len() * 3 || max_x - min_x < eye_width / 6 || max_y - min_y < height / 8 {
        return None;
    }
    EyeMatch::new(gains).map(EyeMatch::gains)
}

/// Ratios of local means tolerate subpixel registration error. Reject the pair of pixels
/// if either is near black (including lens masks) or clipped in any channel. Averages
/// must cover the same surface in both eyes, even when only one lens caught a highlight.
fn patch_gains(rgb: &[u8], width: usize, pair: &Correspondence) -> Option<[f32; 3]> {
    // Matches include six pixels of support around their centres in both eyes.
    const RADIUS: usize = 4;
    const SIDE: usize = 2 * RADIUS + 1;
    let (lx, ly) = pair.left;
    let (rx, ry) = pair.right;
    let mut left = [0u32; 3];
    let mut right = [0u32; 3];
    let mut count = 0;
    for row in 0..SIDE {
        let l = 3 * ((ly - RADIUS + row) * width + lx - RADIUS);
        let r = 3 * ((ry - RADIUS + row) * width + width / 2 + rx - RADIUS);
        for col in 0..SIDE {
            let a = &rgb[l + col * 3..][..3];
            let b = &rgb[r + col * 3..][..3];
            if a.iter().chain(b).all(|v| (16..=239).contains(v)) {
                for c in 0..3 {
                    left[c] += u32::from(a[c]);
                    right[c] += u32::from(b[c]);
                }
                count += 1;
            }
        }
    }
    if count * 2 < SIDE * SIDE {
        return None;
    }
    Some(std::array::from_fn(|c| left[c] as f32 / right[c] as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    const EYE: usize = 256;
    const WIDTH: usize = EYE * 2;

    // A repeatable, detailed view. The camera has a horizontal disparity of five
    // pixels and the right lens records different brightness in each channel.
    fn stereo(gains: [f32; 3]) -> Vec<u8> {
        let mut rgb = vec![0; WIDTH * EYE * 3];
        let mut seed = 12345u32;
        for y in 0..EYE {
            for x in 5..EYE {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let l = (y * WIDTH + x) * 3;
                let r = l + (EYE - 5) * 3;
                for c in 0..3 {
                    rgb[l + c] = 45 + ((seed >> (7 * c + 4)) & 127) as u8;
                    rgb[r + c] = (f32::from(rgb[l + c]) / gains[c]).round() as u8;
                }
            }
        }
        rgb
    }

    #[test]
    fn recovers_brightness_and_tint_with_disparity_and_an_occlusion() {
        let expected = [1.2, 1.1, 0.9];
        let mut rgb = stereo(expected);
        for row in rgb.chunks_exact_mut(WIDTH * 3) {
            row[3 * EYE..3 * (EYE + 58)].fill(255);
        }
        let mut estimator = EyeMatchEstimator::default();
        assert!(estimator.add_frame(&rgb, WIDTH, EYE));
        let gains = estimator.finish().unwrap().gains();
        for c in 0..3 {
            assert!((gains[c] - expected[c]).abs() < 0.01, "{gains:?}");
        }
    }

    #[test]
    fn stable_across_a_bad_sample_but_rejects_conflicting_or_insufficient_evidence() {
        let mut estimator = EyeMatchEstimator::default();
        let neutral = stereo([1.0; 3]);
        let darker = stereo([1.25; 3]);
        assert!(estimator.add_frame(&neutral, WIDTH, EYE));
        assert!(estimator.add_frame(&darker, WIDTH, EYE));
        assert!(estimator.finish().is_none());
        assert!(estimator.add_frame(&neutral, WIDTH, EYE));
        assert_eq!(estimator.finish().unwrap().gains(), [1.0; 3]);
        assert!(!estimator.add_frame(&vec![128; neutral.len()], WIDTH, EYE));
        assert!(estimator.finish().is_none());
    }

    #[test]
    fn rejects_flat_clipped_truncated_and_extreme_frames() {
        let mut estimator = EyeMatchEstimator::default();
        assert!(estimator.finish().is_none());
        assert!(!estimator.add_frame(&[], WIDTH, EYE));
        assert!(!estimator.add_frame(&vec![127; WIDTH * EYE * 3], WIDTH, EYE));
        let mut clipped = stereo([1.0; 3]);
        for pixel in clipped.chunks_exact_mut(3) {
            pixel[0] = 255;
        }
        assert!(!estimator.add_frame(&clipped, WIDTH, EYE));
        assert!(!estimator.add_frame(&stereo([2.0; 3]), WIDTH, EYE));
        assert!(estimator.finish().is_none());
    }
}
