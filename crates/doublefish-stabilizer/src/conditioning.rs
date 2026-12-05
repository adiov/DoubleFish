//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Conditioning.cs.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::analysis_options::{AnalysisOptions, LumaTransfer};
use crate::dotnet::{
    clamp_f64, cmath, compare_f32, intro_sort_by, max_f64, min_f64, sort_f32, sort_f64,
};
use crate::frames::LumaImage;
use crate::keypoints::KeypointDetector;

/// How the working picture is prepared for dark, noisy footage before keypoint detection (this module's own).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NoiseConditioning {
    /// Default. The noise is measured on the pictures and a pedestal and a Gaussian pre-blur are derived from
    /// it. They are applied per frame pair, along the clip: a pair whose plain picture gives tight matches keeps
    /// it; any other pair is also solved with the conditioned picture, which is used when it does better. A clip
    /// on which no pair needs the conditioned picture is bit-identical to `Off`.
    #[default]
    Automatic = 0,

    /// No pedestal, no pre-blur: the picture is used as delivered.
    Off = 1,

    /// The caller's `fixed_pedestal` and `fixed_blur_sigma` are applied to every picture. The adaptive response
    /// threshold is used as in automatic mode, with a floor from the noise of the first frames.
    Fixed = 2,
}

/// Noise of the working picture, measured from the picture itself. Model: variance of a working pixel =
/// `shot_gain * (level - dark_level) + dark_noise_sigma^2`, all in the units of the delivered luma.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseEstimate {
    /// Median level of the darkest blocks (about 0 for black-subtracted footage with an unlit surround).
    pub dark_level: f64,
    /// Noise standard deviation of one working pixel at `dark_level`.
    pub dark_noise_sigma: f64,
    /// Increase of the noise variance per unit of level; 0 when the picture does not allow a measurement.
    pub shot_gain: f64,
    /// Median block level of the whole picture.
    pub median_level: f64,
    /// Blocks (8 x 8 working pixels) that entered the measurement, of all frames used.
    pub blocks: i32,
    /// Level bins that supported the `shot_gain` fit.
    pub gain_bins: i32,
    /// Eye pictures used.
    pub pictures: i32,
}

/// A pedestal / pre-blur setting for the working picture before detection, and the noise measurement behind it.
#[derive(Clone, Debug)]
pub struct InputConditioning {
    pub mode: NoiseConditioning,

    /// Added to the (pre-blurred) linear luma before the tone curve; units of the delivered luma. May be negative.
    pub pedestal: f64,

    /// Standard deviation, working pixels, of the Gaussian blur applied to the linear luma before the tone curve. 0 = none.
    pub blur_sigma: f64,

    /// Predicted noise standard deviation in the detector's units (picture mean = 64) after the pedestal, the tone
    /// curve and the fixed 5 x 5 blur, WITHOUT the extra pre-blur. NaN when no noise estimate exists.
    pub noise_level: f64,

    /// Floor of the adaptive response threshold for the conditioned picture. 0 = the fixed threshold is used alone.
    pub response_floor: f64,

    /// In the analysis summary (automatic mode): scatter (working pixels) of the frame-to-frame matches WITHOUT
    /// conditioning, for the frame pair with the median expected error among all pairs solved with the plain
    /// picture. NaN when the noise never called for conditioning. Infinity = too few matches.
    pub probe_plain_scatter_pixels: f64,

    /// The same over the pairs that were solved WITH conditioning; NaN when none was.
    pub probe_conditioned_scatter_pixels: f64,

    /// Expected one-frame error (degrees) of that plain pair; NaN when not tested.
    pub probe_plain_error_degrees: f64,

    /// The same for the conditioned pair.
    pub probe_conditioned_error_degrees: f64,

    /// The measurement behind an automatic choice; `None` for Off / Fixed or when the pictures did not allow one.
    pub noise: Option<NoiseEstimate>,
}

impl Default for InputConditioning {
    fn default() -> Self {
        InputConditioning {
            mode: NoiseConditioning::Off,
            pedestal: 0.0,
            blur_sigma: 0.0,
            noise_level: f64::NAN,
            response_floor: 0.0,
            probe_plain_scatter_pixels: f64::NAN,
            probe_conditioned_scatter_pixels: f64::NAN,
            probe_plain_error_degrees: f64::NAN,
            probe_conditioned_error_degrees: f64::NAN,
            noise: None,
        }
    }
}

impl InputConditioning {
    /// No pedestal, no pre-blur.
    pub fn none() -> InputConditioning {
        InputConditioning::default()
    }

    /// True when a pedestal or a pre-blur is applied.
    pub fn active(&self) -> bool {
        self.pedestal != 0.0 || self.blur_sigma > 0.0
    }
}

/// Mean and second-difference noise variance of one 8 x 8 block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockStat {
    pub mean: f32,
    pub variance: f32,
}

/// Noise measurement from the picture alone (no second frame, no lens knowledge); see the C# class comment.
/// The picture is cut into 8 x 8 blocks. Per block: the mean, and a noise variance from the second differences
/// along rows and columns. Blocks are sorted by mean. The noise at the dark end is the lower quartile of the
/// variances of the darkest 5 % of the blocks; the growth with level is the median, over 16 equally filled level
/// bins, of (lower-quartile variance - dark variance) / (level - dark level).
pub(crate) mod noise_estimator {
    use super::*;

    const BLOCK: usize = 8;
    const BINS: i64 = 16;
    const DARK_FRACTION: f64 = 0.05;
    const MINIMUM_BLOCKS: usize = 400;

    /// Noise standard deviation factor of the 5 x 5 binomial blur [1 4 6 4 1] / 16 in both directions: 70 / 256.
    pub const BINOMIAL_NOISE_FACTOR: f64 = 70.0 / 256.0;

    /// Lower quartile of the block statistic divided by the true variance, for white Gaussian noise.
    pub fn lower_quartile_ratio() -> f64 {
        static RATIO: OnceLock<f64> = OnceLock::new();
        *RATIO.get_or_init(simulate_lower_quartile)
    }

    /// Appends the block statistics of one picture.
    pub fn measure(image: &LumaImage, noisy: &mut Vec<BlockStat>, all_means: &mut Vec<f32>) {
        let (w, h) = (image.width as usize, image.height as usize);
        let p = &image.pixels;
        let mut y0 = 0;
        while y0 + BLOCK <= h {
            let mut x0 = 0;
            while x0 + BLOCK <= w {
                let (mean, variance) = statistic(p, y0 * w + x0, w);
                if mean.is_finite() && variance.is_finite() {
                    all_means.push(mean);
                    if variance > 0.0 {
                        noisy.push(BlockStat { mean, variance });
                    }
                }

                x0 += BLOCK;
            }

            y0 += BLOCK;
        }
    }

    /// Mean and second-difference noise variance of the 8 x 8 block starting at `origin`.
    pub fn statistic(p: &[f32], origin: usize, stride: usize) -> (f32, f32) {
        let (mut sum, mut squares) = (0f32, 0f32);
        for y in 0..BLOCK {
            let o = origin + y * stride;
            for x in 0..BLOCK {
                sum += p[o + x];
            }

            for x in 1..BLOCK - 1 {
                let d = p[o + x - 1] - 2.0 * p[o + x] + p[o + x + 1];
                squares += d * d;
            }
        }

        for y in 1..BLOCK - 1 {
            let o = origin + y * stride;
            for x in 0..BLOCK {
                let d = p[o + x - stride] - 2.0 * p[o + x] + p[o + x + stride];
                squares += d * d;
            }
        }

        const DIFFERENCES: usize = 2 * BLOCK * (BLOCK - 2);
        (
            sum / (BLOCK * BLOCK) as f32,
            squares / (6f32 * DIFFERENCES as f32),
        )
    }

    /// The noise model of the pooled blocks; `None` when there are too few usable blocks.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn fit(noisy: &[BlockStat], all_means: &[f32], pictures: i32) -> Option<NoiseEstimate> {
        if noisy.len() < MINIMUM_BLOCKS {
            return None;
        }

        // Array.Sort with a comparison is not stable: the order of blocks of equal mean decides which variances
        // fall into a bin, so the .NET algorithm itself is used.
        let mut sorted = noisy.to_vec();
        intro_sort_by(&mut sorted, &|a: &BlockStat, b: &BlockStat| {
            compare_f32(a.mean, b.mean)
        });
        let dark = 50.max((sorted.len() as f64 * DARK_FRACTION) as i32) as usize;
        let dark_level = quantile(&sorted, 0, dark, |s| s.mean, 0.5);
        let dark_variance =
            quantile(&sorted, 0, dark, |s| s.variance, 0.25) / lower_quartile_ratio();
        if !(dark_variance > 0.0) {
            return None;
        }

        let dark_sigma = dark_variance.sqrt();
        let mut slopes: Vec<f64> = Vec::new();
        let rest = sorted.len() as i64 - dark as i64;
        for k in 0..BINS {
            let from = (dark as i64 + rest * k / BINS) as usize;
            let to = (dark as i64 + rest * (k + 1) / BINS) as usize;
            if (to as i64 - from as i64) < 20 {
                continue;
            }

            let level = quantile(&sorted, from, to, |s| s.mean, 0.5);
            let variance =
                quantile(&sorted, from, to, |s| s.variance, 0.25) / lower_quartile_ratio();
            if level - dark_level > dark_sigma {
                slopes.push((variance - dark_variance) / (level - dark_level));
            }
        }

        let mut gain = 0.0;
        if slopes.len() >= 3 {
            sort_f64(&mut slopes);
            let count = slopes.len();
            gain = max_f64(
                0.0,
                if count % 2 == 1 {
                    slopes[count / 2]
                } else {
                    0.5 * (slopes[count / 2 - 1] + slopes[count / 2])
                },
            );
        }

        let mut means = all_means.to_vec();
        sort_f32(&mut means);
        Some(NoiseEstimate {
            dark_level,
            dark_noise_sigma: dark_sigma,
            shot_gain: gain,
            median_level: means[means.len() / 2] as f64,
            blocks: sorted.len() as i32,
            gain_bins: slopes.len() as i32,
            pictures,
        })
    }

    /// Mean of the tone-mapped picture, from the block means (what the detector scales to 64).
    fn tone_mean(all_means: &[f32], pedestal: f64, sqrt: bool) -> f64 {
        let mut sum = 0.0;
        for m in all_means {
            let v = max_f64(*m as f64 + pedestal, 0.0);
            sum += if sqrt { v.sqrt() } else { v };
        }

        sum / all_means.len().max(1) as f64
    }

    /// Pedestal and pre-blur for a measured noise model.
    /// Pedestal: the variance-stabilising one for variance = gain * x + sigma^2, limited to `max_pedestal_sigmas`
    /// dark-noise sigmas (also the value used when the gain could not be measured). Pre-blur: the smallest
    /// Gaussian that brings the noise, in the detector's units behind the fixed 5 x 5 blur, down to
    /// `target_noise_level`. No blur needed = nothing is changed at all.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn derive(
        noise: &NoiseEstimate,
        all_means: &[f32],
        options: &AnalysisOptions,
    ) -> InputConditioning {
        let sigma = noise.dark_noise_sigma;
        let cap = options.max_pedestal_sigmas * sigma;
        let mut pedestal = if noise.shot_gain > 0.0 {
            min_f64(sigma * sigma / noise.shot_gain, cap)
        } else {
            cap
        };

        // The darkest level of the picture is NOT taken off: a scene without any black in it has a dark level
        // that is light, not an offset. The data is expected black-subtracted, as the frame provider's contract says.
        let above = max_f64(noise.dark_level, 0.0) + pedestal;
        let sqrt = options.transfer == LumaTransfer::SquareRoot;
        if !sqrt {
            pedestal = 0.0; // a linear tone curve has no use for a pedestal
        }

        let mean = tone_mean(all_means, pedestal, sqrt);
        if !(mean > 0.0) || !mean.is_finite() {
            return InputConditioning {
                mode: NoiseConditioning::Automatic,
                noise: Some(noise.clone()),
                ..InputConditioning::default()
            };
        }

        // Noise behind the tone curve at the dark level (the noisiest place once the pedestal is in).
        let tone = if sqrt {
            sigma / (2.0 * max_f64(above, 1e-30).sqrt())
        } else {
            sigma
        };
        let per_pixel = 64.0 * tone / mean;
        let level = per_pixel * BINOMIAL_NOISE_FACTOR;
        if !(level > options.target_noise_level) {
            return InputConditioning {
                mode: NoiseConditioning::Automatic,
                noise: Some(noise.clone()),
                noise_level: level,
                ..InputConditioning::default()
            };
        }

        // Gaussian of sigma s followed by the 5 x 5 binomial (variance 1 per axis): noise factor 1 / (2 sqrt(pi) sqrt(s^2 + 1)).
        let total = per_pixel / (2.0 * PI.sqrt() * options.target_noise_level);
        let mut blur = max_f64(total * total - 1.0, 0.0).sqrt();
        blur = clamp_f64(blur, options.min_blur_sigma, options.max_blur_sigma);
        let floor = options.noise_floor_factor
            * KeypointDetector::noise_response(per_pixel, blur, options.harris_k);
        InputConditioning {
            mode: NoiseConditioning::Automatic,
            noise: Some(noise.clone()),
            noise_level: level,
            pedestal,
            blur_sigma: blur,
            response_floor: floor,
            ..InputConditioning::default()
        }
    }

    /// The caller's pedestal and pre-blur (`NoiseConditioning::Fixed`) with the predicted noise level and the
    /// floor of the adaptive response threshold that the measured noise gives for them, exactly as [`derive`]
    /// computes both for its own values. Without a noise measurement the floor is 0 (fixed response threshold).
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn derive_fixed(
        noise: Option<&NoiseEstimate>,
        all_means: &[f32],
        options: &AnalysisOptions,
        pedestal: f64,
        blur: f64,
    ) -> InputConditioning {
        let given = InputConditioning {
            mode: NoiseConditioning::Fixed,
            pedestal,
            blur_sigma: blur,
            noise: noise.cloned(),
            ..InputConditioning::default()
        };
        let Some(noise) = noise else {
            return given;
        };
        if !given.active() {
            return given;
        }

        let sqrt = options.transfer == LumaTransfer::SquareRoot;
        let sigma = noise.dark_noise_sigma;
        let above = max_f64(noise.dark_level, 0.0) + pedestal;
        let mean = tone_mean(all_means, pedestal, sqrt);
        if !(mean > 0.0) || !mean.is_finite() {
            return given;
        }

        // Without a pedestal the tone curve is steepest one noise sigma above black; never evaluated below that.
        let tone = if sqrt {
            sigma / (2.0 * max_f64(above, sigma).sqrt())
        } else {
            sigma
        };
        let per_pixel = 64.0 * tone / mean;
        let floor = if per_pixel.is_finite() && per_pixel > 0.0 {
            options.noise_floor_factor
                * KeypointDetector::noise_response(per_pixel, blur, options.harris_k)
        } else {
            0.0
        };
        InputConditioning {
            noise_level: per_pixel * BINOMIAL_NOISE_FACTOR,
            response_floor: floor,
            ..given
        }
    }

    /// The same conditioning with another pre-blur sigma, and the floor of the adaptive response threshold that belongs to it.
    pub fn with_blur(
        conditioning: &InputConditioning,
        blur: f64,
        options: &AnalysisOptions,
    ) -> InputConditioning {
        let per_pixel = conditioning.noise_level / BINOMIAL_NOISE_FACTOR;
        let floor = if per_pixel.is_finite() && per_pixel > 0.0 {
            options.noise_floor_factor
                * KeypointDetector::noise_response(per_pixel, blur, options.harris_k)
        } else {
            conditioning.response_floor
        };
        InputConditioning {
            blur_sigma: blur,
            response_floor: floor,
            ..conditioning.clone()
        }
    }

    fn quantile(
        sorted: &[BlockStat],
        from: usize,
        to: usize,
        select: impl Fn(&BlockStat) -> f32,
        q: f64,
    ) -> f64 {
        let mut values: Vec<f32> = sorted[from..to].iter().map(select).collect();
        sort_f32(&mut values);
        let index = ((q * values.len() as f64) as i32).clamp(0, values.len() as i32 - 1);
        values[index as usize] as f64
    }

    fn simulate_lower_quartile() -> f64 {
        // 20000 blocks of unit Gaussian noise, fixed seed: the lower quartile of the block statistic.
        const BLOCKS: usize = 20000;
        let mut p = [0f32; BLOCK * BLOCK];
        let mut v = vec![0f32; BLOCKS];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / 9007199254740992.0
        };

        for value in v.iter_mut() {
            for i in (0..p.len()).step_by(2) {
                let radius = (-2.0 * cmath::ln(uniform())).sqrt();
                let angle = 2.0 * PI * uniform();
                p[i] = (radius * cmath::cos(angle)) as f32;
                p[i + 1] = (radius * cmath::sin(angle)) as f32;
            }

            *value = statistic(&p, 0, BLOCK).1;
        }

        sort_f32(&mut v);
        v[BLOCKS / 4] as f64
    }
}

/// Separable Gaussian blur with clamped edges. The C# vectorises both passes; every lane computes exactly what
/// the scalar remainder loop computes (same operations in the same order), so the scalar form is used here.
pub(crate) mod gaussian_blur {
    use super::*;

    /// Normalised half kernel k[0..r] (k[0] = centre), r = ceil(3 sigma), at least 1.
    pub fn kernel(sigma: f64) -> Vec<f32> {
        let radius = 1.max((3.0 * sigma).ceil() as i32) as usize;
        let mut k = vec![0f64; radius + 1];
        let mut sum = 0.0;
        for (i, entry) in k.iter_mut().enumerate() {
            *entry = cmath::exp(-(i as f64) * i as f64 / (2.0 * sigma * sigma));
            sum += if i == 0 { *entry } else { 2.0 * *entry };
        }

        k.iter().map(|value| (value / sum) as f32).collect()
    }

    /// Blurs `source` (w x h) into `destination`; `scratch` needs w * h samples.
    pub fn apply(
        source: &[f32],
        destination: &mut [f32],
        scratch: &mut [f32],
        w: usize,
        h: usize,
        kernel: &[f32],
    ) {
        rows(source, scratch, w, h, kernel);
        columns(scratch, destination, w, h, kernel);
    }

    /// The same with source and destination in one array.
    pub fn apply_in_place(
        data: &mut [f32],
        scratch: &mut [f32],
        w: usize,
        h: usize,
        kernel: &[f32],
    ) {
        rows(data, scratch, w, h, kernel);
        columns(scratch, data, w, h, kernel);
    }

    // Rows: source -> scratch.
    fn rows(source: &[f32], scratch: &mut [f32], w: usize, h: usize, kernel: &[f32]) {
        let r = kernel.len() - 1;
        let mut padded = vec![0f32; w + 2 * r];
        for y in 0..h {
            let row = &source[y * w..(y + 1) * w];
            padded[r..r + w].copy_from_slice(row);
            padded[..r].fill(row[0]);
            padded[r + w..].fill(row[w - 1]);
            let dst = &mut scratch[y * w..(y + 1) * w];
            for (x, out) in dst.iter_mut().enumerate() {
                let mut acc = padded[x + r] * kernel[0];
                for i in 1..=r {
                    acc += (padded[x + r - i] + padded[x + r + i]) * kernel[i];
                }

                *out = acc;
            }
        }
    }

    // Columns: scratch -> destination, one output row at a time, tap by tap over whole rows.
    fn columns(scratch: &[f32], destination: &mut [f32], w: usize, h: usize, kernel: &[f32]) {
        let r = kernel.len() - 1;
        let mut line = vec![0f32; w];
        for y in 0..h {
            let centre = &scratch[y * w..(y + 1) * w];
            for x in 0..w {
                line[x] = centre[x] * kernel[0];
            }

            for i in 1..=r {
                let above = y.saturating_sub(i) * w;
                let below = (y + i).min(h - 1) * w;
                let (a, b) = (&scratch[above..above + w], &scratch[below..below + w]);
                let ki = kernel[i];
                for x in 0..w {
                    line[x] += (a[x] + b[x]) * ki;
                }
            }

            destination[y * w..(y + 1) * w].copy_from_slice(&line);
        }
    }
}
