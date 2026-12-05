//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Keypoints.cs.
//!
//! The C# vectorises the picture loops with `Vector<float>`. Every lane computes what the scalar remainder loop
//! computes, with one exception (`accumulate`, see there), so the scalar form is used; where the two differ the
//! 8-lane layout is reproduced (PORTING.md).

use std::f64::consts::PI;

use crate::analysis_options::{AnalysisOptions, LumaTransfer};
use crate::conditioning::{gaussian_blur, InputConditioning};
use crate::dotnet::{clamp_f32, clamp_f64, cmath, max_f32, sort_f32};
use crate::error::StabilizerError;
use crate::frames::LumaImage;
use crate::lens_model::EyeProjection;

/// Lanes of `Vector<float>` the C# results were produced with (AVX2).
const VECTOR_LANES: usize = 8;

/// Keypoints of one eye of one frame: position, unit ray in the rig frame, 128-bit binary descriptor.
#[derive(Clone, Debug, Default)]
pub(crate) struct EyeKeypoints {
    pub count: usize,
    pub width: i32,
    pub height: i32,
    pub x: Vec<f32>, // working pixels, sub-pixel
    pub y: Vec<f32>,
    pub rx: Vec<f32>, // unit ray, rig frame
    pub ry: Vec<f32>,
    pub rz: Vec<f32>,
    pub d0: Vec<u64>,
    pub d1: Vec<u64>,
}

impl EyeKeypoints {
    pub fn new(capacity: usize) -> EyeKeypoints {
        EyeKeypoints {
            count: 0,
            width: 0,
            height: 0,
            x: vec![0.0; capacity],
            y: vec![0.0; capacity],
            rx: vec![0.0; capacity],
            ry: vec![0.0; capacity],
            rz: vec![0.0; capacity],
            d0: vec![0; capacity],
            d1: vec![0; capacity],
        }
    }

    pub fn empty() -> EyeKeypoints {
        EyeKeypoints::new(0)
    }
}

/// This module's own detector and descriptor, shaped by the facts of note 05 section 4.4:
/// single scale, 5x5 pre-blur, keypoints bucketed in a grid with a fixed quota per cell, a 128-bit
/// binary descriptor over a 25-pixel patch. Here: Harris corners with a 3x3 non-maximum test and a
/// parabolic sub-pixel fit, and 128 fixed pseudo-random intensity comparisons.
/// Deterministic: the output depends only on the picture and the options.
#[derive(Clone, Debug)]
pub(crate) struct KeypointDetector {
    options: AnalysisOptions,
    half: i32,
    pedestal: f32,
    pre_blur: Option<Vec<f32>>,
    pre_blur_reach: i32,
    scan_threshold: f32,
    keypoint_target: i32,
    test_dx1: [i32; 128],
    test_dy1: [i32; 128],
    test_dx2: [i32; 128],
    test_dy2: [i32; 128],
}

impl KeypointDetector {
    pub fn new(
        options: &AnalysisOptions,
        conditioning: Option<&InputConditioning>,
    ) -> Result<KeypointDetector, StabilizerError> {
        options.validate()?;
        let half = options.patch_size / 2;
        let none = InputConditioning::none();
        let conditioning = conditioning.unwrap_or(&none);
        let pedestal = conditioning.pedestal as f32;
        let mut pre_blur = None;
        let mut pre_blur_reach = 0;
        if conditioning.blur_sigma > 0.0 {
            let kernel = gaussian_blur::kernel(conditioning.blur_sigma);
            pre_blur_reach = kernel.len() as i32 - 1;
            pre_blur = Some(kernel);
        }

        // Conditioned pictures are flat (pedestal) and soft (pre-blur): the fixed response threshold can leave
        // too few corners. Then weaker ones are admitted, down to a floor set by the response of the noise itself.
        let mut scan_threshold = options.response_threshold as f32;
        let mut keypoint_target = 0;
        if conditioning.active()
            && options.conditioned_keypoint_target > 0
            && conditioning.response_floor > 0.0
            && conditioning.response_floor < options.response_threshold
        {
            scan_threshold = conditioning.response_floor as f32;
            keypoint_target = options.conditioned_keypoint_target;
        }

        // Fixed comparison pattern: offsets drawn from a bell-shaped distribution over the patch.
        let mut state: u32 = 0x9E37_79B9;
        let mut next = || -> i32 {
            // Sum of four uniform draws, roughly Gaussian with sigma = half / 2.4, clamped to the patch.
            let mut sum = 0.0f64;
            for _ in 0..4 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                sum += (state >> 8) as f64 / 16777216.0;
            }

            let v = (sum - 2.0) * 1.7320508 * (half as f64 / 2.4);
            clamp_f64(v.round_ties_even(), -half as f64, half as f64) as i32
        };

        let (mut dx1, mut dy1, mut dx2, mut dy2) =
            ([0i32; 128], [0i32; 128], [0i32; 128], [0i32; 128]);
        for i in 0..128 {
            loop {
                dx1[i] = next();
                dy1[i] = next();
                dx2[i] = next();
                dy2[i] = next();
                if !(dx1[i] == dx2[i] && dy1[i] == dy2[i]) {
                    break;
                }
            }
        }

        Ok(KeypointDetector {
            options: options.clone(),
            half,
            pedestal,
            pre_blur,
            pre_blur_reach,
            scan_threshold,
            keypoint_target,
            test_dx1: dx1,
            test_dy1: dy1,
            test_dx2: dx2,
            test_dy2: dy2,
        })
    }

    pub fn detect(&self, image: &LumaImage, projection: &EyeProjection) -> EyeKeypoints {
        let options = &self.options;
        let (w, h) = (image.width, image.height);
        let n = (w * h) as usize;
        let margin_x = options.horizontal_margin.max(self.half + 4);
        let margin_top = options.top_margin.max(self.half + 4);
        let margin_bottom = options.bottom_margin.max(self.half + 4);
        if w - 2 * margin_x < options.grid_columns
            || h - margin_top - margin_bottom < options.grid_rows
        {
            return EyeKeypoints::empty();
        }

        // Non-finite samples (NaN, infinity) would otherwise turn into features that are fixed to the
        // pixel grid and pull the motion towards zero. Isolated ones are filled in; keypoints near
        // larger non-finite areas are dropped; a picture with too many of them is not analysed.
        let mut hole: Option<Vec<bool>> = None;
        let mut repaired: Option<Vec<f32>> = None;
        let invalid = Self::count_non_finite(&image.pixels, n);
        if invalid > 0 {
            if invalid as f64 > options.max_invalid_pixel_fraction * n as f64 {
                return EyeKeypoints::empty();
            }

            let (fixed_up, holes) = Self::repair(&image.pixels, w as usize, h as usize);
            repaired = Some(fixed_up);
            hole = holes;
        }

        let mut horizontal = vec![0f32; n];
        let mut blur = vec![0f32; n];
        let mut response = vec![0f32; n];
        let mut src: &[f32] = repaired.as_deref().unwrap_or(&image.pixels[..n]);

        // Conditioning for noisy footage: Gaussian blur of the LINEAR luma (negative samples take part, so
        // the mean of the noise stays zero), then the pedestal, then the tone curve.
        let mut conditioned: Vec<f32>;
        if let Some(kernel) = &self.pre_blur {
            conditioned = vec![0f32; n];
            gaussian_blur::apply(
                src,
                &mut conditioned,
                &mut horizontal,
                w as usize,
                h as usize,
                kernel,
            );
            src = &conditioned;
        }

        self.detect_conditioned(
            image,
            projection,
            src,
            hole.as_deref(),
            &mut horizontal,
            &mut blur,
            &mut response,
            margin_x,
            margin_top,
            margin_bottom,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
    fn detect_conditioned(
        &self,
        image: &LumaImage,
        projection: &EyeProjection,
        src: &[f32],
        hole: Option<&[bool]>,
        horizontal: &mut [f32],
        blur: &mut [f32],
        response: &mut [f32],
        margin_x: i32,
        margin_top: i32,
        margin_bottom: i32,
    ) -> EyeKeypoints {
        let (w, h) = (image.width as usize, image.height as usize);
        let sqrt = self.options.transfer == LumaTransfer::SquareRoot;
        let add = self.pedestal;

        // Level normalisation: mean of the tone-mapped picture becomes 64.
        let mut sum = 0.0f64;
        let mut count: i64 = 0;
        for y in (0..h).step_by(8) {
            let o = y * w;
            for x in (0..w).step_by(8) {
                let v = src[o + x] + add;
                if v > 0.0 {
                    sum += if sqrt { (v as f64).sqrt() } else { v as f64 };
                }

                count += 1;
            }
        }

        if !(sum > 0.0) || sum.is_infinite() {
            return EyeKeypoints::empty();
        }

        let gain = (64.0 * count as f64 / sum) as f32;
        Self::blur(src, w, h, gain, sqrt, add, horizontal, blur);
        Self::harris(blur, w, h, self.options.harris_k as f32, response);
        self.select(
            image,
            projection,
            blur,
            response,
            hole,
            margin_x,
            margin_top,
            margin_bottom,
        )
    }

    /// Number of NaN / infinite samples among the first `n`.
    pub(crate) fn count_non_finite(pixels: &[f32], n: usize) -> i32 {
        pixels[..n].iter().filter(|v| !v.is_finite()).count() as i32
    }

    /// Returns a copy in which every non-finite sample is replaced. A sample with at least six finite
    /// neighbours (an isolated defect) gets their mean and is then treated as good. The others are
    /// filled from their surroundings in a few sweeps (0 where nothing finite is near) and reported in
    /// the hole map; keypoints whose patch touches a hole are dropped.
    pub(crate) fn repair(source: &[f32], w: usize, h: usize) -> (Vec<f32>, Option<Vec<bool>>) {
        let n = w * h;
        let mut fixed_up = source[..n].to_vec();
        let mut pending: Vec<usize> = Vec::new();
        let mut holes: Option<Vec<bool>> = None;
        for i in 0..n {
            if source[i].is_finite() {
                continue;
            }

            let (sum, count) = Self::neighbours(source, w, h, i);
            if count >= 6 {
                fixed_up[i] = sum / count as f32;
            } else {
                holes.get_or_insert_with(|| vec![false; n])[i] = true;
                fixed_up[i] = f32::NAN;
                pending.push(i);
            }
        }

        // Grow the surroundings into the holes, a ring per sweep.
        let mut sweep = 0;
        while sweep < 64 && !pending.is_empty() {
            let mut next: Vec<usize> = Vec::new();
            let mut values: Vec<(usize, f32)> = Vec::new();
            for &i in &pending {
                let (sum, count) = Self::neighbours(&fixed_up, w, h, i);
                if count > 0 {
                    values.push((i, sum / count as f32));
                } else {
                    next.push(i);
                }
            }

            for &(index, value) in &values {
                fixed_up[index] = value;
            }

            if values.is_empty() {
                break;
            }

            pending = next;
            sweep += 1;
        }

        for &i in &pending {
            if !fixed_up[i].is_finite() {
                fixed_up[i] = 0.0;
            }
        }

        (fixed_up, holes)
    }

    fn neighbours(pixels: &[f32], w: usize, h: usize, index: usize) -> (f32, i32) {
        let (x, y) = ((index % w) as i64, (index / w) as i64);
        let mut sum = 0f32;
        let mut count = 0;
        for dy in -1i64..=1 {
            let yy = y + dy;
            if yy < 0 || yy >= h as i64 {
                continue;
            }

            for dx in -1i64..=1 {
                let xx = x + dx;
                if (dx == 0 && dy == 0) || xx < 0 || xx >= w as i64 {
                    continue;
                }

                let v = pixels[yy as usize * w + xx as usize];
                if v.is_finite() {
                    sum += v;
                    count += 1;
                }
            }
        }

        (sum, count)
    }

    /// The largest corner response that pure noise produces in a conditioned picture: a 384 x 384 field of white
    /// Gaussian noise of the given standard deviation (detector units, before any blur) around the level 64 goes
    /// through the pre-blur, the 5 x 5 blur and the response; fixed seed. Used as the floor of the adaptive threshold.
    pub(crate) fn noise_response(noise_per_pixel: f64, blur_sigma: f64, harris_k: f64) -> f64 {
        const SIZE: usize = 384;
        let mut field = vec![0f32; SIZE * SIZE];
        let mut a = vec![0f32; SIZE * SIZE];
        let mut b = vec![0f32; SIZE * SIZE];
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / 9007199254740992.0
        };

        for i in (0..field.len()).step_by(2) {
            let radius = (-2.0 * cmath::ln(uniform())).sqrt() * noise_per_pixel;
            let angle = 2.0 * PI * uniform();
            field[i] = (64.0 + radius * cmath::cos(angle)) as f32;
            field[i + 1] = (64.0 + radius * cmath::sin(angle)) as f32;
        }

        if blur_sigma > 0.0 {
            gaussian_blur::apply_in_place(
                &mut field,
                &mut a,
                SIZE,
                SIZE,
                &gaussian_blur::kernel(blur_sigma),
            );
        }

        Self::blur(&field, SIZE, SIZE, 1.0, false, 0.0, &mut a, &mut b);
        Self::harris(&b, SIZE, SIZE, harris_k as f32, &mut a);
        let border = 8 + (3.0 * blur_sigma).ceil() as i32;
        let mut max = 0f32;
        let (from, to) = (border as i64, SIZE as i64 - border as i64);
        for y in from..to {
            for x in from..to {
                max = max_f32(max, a[y as usize * SIZE + x as usize]);
            }
        }

        max as f64
    }

    /// Tone curve, level gain and the separable 5x5 binomial blur [1 4 6 4 1] / 16 with clamped edges.
    #[allow(clippy::too_many_arguments)]
    fn blur(
        src: &[f32],
        w: usize,
        h: usize,
        gain: f32,
        sqrt: bool,
        pedestal: f32,
        horizontal: &mut [f32],
        blur: &mut [f32],
    ) {
        let mut padded = vec![0f32; w + 4];
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                let v = max_f32(row[x] + pedestal, 0.0);
                padded[2 + x] = (if sqrt { v.sqrt() } else { v }) * gain;
            }

            padded[1] = padded[2];
            padded[0] = padded[1];
            padded[w + 3] = padded[w + 1];
            padded[w + 2] = padded[w + 3];

            let dst = &mut horizontal[y * w..(y + 1) * w];
            let p = &padded;
            for x in 0..w {
                dst[x] = (p[x] + p[x + 4]) * (1f32 / 16f32)
                    + (p[x + 1] + p[x + 3]) * (4f32 / 16f32)
                    + p[x + 2] * (6f32 / 16f32);
            }
        }

        for y in 0..h {
            let a = &horizontal[y.saturating_sub(2) * w..];
            let b = &horizontal[y.saturating_sub(1) * w..];
            let c = &horizontal[y * w..];
            let d = &horizontal[(y + 1).min(h - 1) * w..];
            let e = &horizontal[(y + 2).min(h - 1) * w..];
            let dst = &mut blur[y * w..(y + 1) * w];
            for x in 0..w {
                dst[x] = (a[x] + e[x]) * (1f32 / 16f32)
                    + (b[x] + d[x]) * (4f32 / 16f32)
                    + c[x] * (6f32 / 16f32);
            }
        }
    }

    /// Harris response det(M) - k * trace(M)^2 with M summed over a 5x5 window of central-difference gradients.
    fn harris(blur: &[f32], w: usize, h: usize, k: f32, response: &mut [f32]) {
        response[..w * h].fill(0.0);
        let (mut pxx, mut pyy, mut pxy) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
        let (mut txx, mut tyy, mut txy) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
        let (mut cxx, mut cyy, mut cxy) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
        let mut ring_xx = vec![vec![0f32; w]; 5];
        let mut ring_yy = vec![vec![0f32; w]; 5];
        let mut ring_xy = vec![vec![0f32; w]; 5];
        if h < 2 || w < 2 {
            return;
        }

        for y in 1..=h - 2 {
            let up = &blur[(y - 1) * w..y * w];
            let mid = &blur[y * w..(y + 1) * w];
            let down = &blur[(y + 1) * w..(y + 2) * w];
            for x in 1..=w - 2 {
                let (ix, iy) = (mid[x + 1] - mid[x - 1], down[x] - up[x]);
                pxx[x] = ix * ix;
                pyy[x] = iy * iy;
                pxy[x] = ix * iy;
            }

            Self::box5(&pxx, &mut txx, w);
            Self::box5(&pyy, &mut tyy, w);
            Self::box5(&pxy, &mut txy, w);

            let slot = y % 5;
            Self::accumulate(&mut cxx, &txx, &mut ring_xx[slot], w);
            Self::accumulate(&mut cyy, &tyy, &mut ring_yy[slot], w);
            Self::accumulate(&mut cxy, &txy, &mut ring_xy[slot], w);

            if y < 5 {
                continue;
            }

            let dst = &mut response[(y - 2) * w..(y - 1) * w];
            for x in 3..w.saturating_sub(3) {
                let (a, b, c) = (cxx[x], cyy[x], cxy[x]);
                dst[x] = a * b - c * c - k * (a + b) * (a + b);
            }
        }
    }

    fn box5(p: &[f32], t: &mut [f32], w: usize) {
        for x in 2..w.saturating_sub(2) {
            t[x] = p[x - 2] + p[x - 1] + p[x] + p[x + 1] + p[x + 2];
        }
    }

    /// Running column sum over five rows. The C# vector loop computes `(column + fresh) - old` and its scalar
    /// remainder `column + (fresh - old)`, which round differently: the first `w - w % 8` columns take the
    /// vector form (8 lanes), the rest the scalar one.
    fn accumulate(column: &mut [f32], fresh: &[f32], old: &mut [f32], w: usize) {
        let vectorised = w - w % VECTOR_LANES;
        for x in 0..w {
            column[x] = if x < vectorised {
                column[x] + fresh[x] - old[x]
            } else {
                column[x] + (fresh[x] - old[x])
            };
        }

        old[..w].copy_from_slice(&fresh[..w]);
    }

    /// True when the square patch of half side `reach` around (x, y) contains a hole.
    fn touches_hole(hole: &[bool], w: i32, h: i32, x: i32, y: i32, reach: i32) -> bool {
        let (x0, x1, y0, y1) = (
            (x - reach).max(0),
            (x + reach).min(w - 1),
            (y - reach).max(0),
            (y + reach).min(h - 1),
        );
        for yy in y0..=y1 {
            let start = (yy * w + x0) as usize;
            if hole[start..start + (x1 - x0 + 1) as usize].contains(&true) {
                return true;
            }
        }

        false
    }

    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        image: &LumaImage,
        projection: &EyeProjection,
        blur: &[f32],
        response: &[f32],
        hole: Option<&[bool]>,
        margin_x: i32,
        margin_top: i32,
        margin_bottom: i32,
    ) -> EyeKeypoints {
        let options = &self.options;
        let (w, h) = (image.width, image.height);
        let wu = w as usize;
        let (cols, rows, quota) = (
            options.grid_columns as usize,
            options.grid_rows as usize,
            options.keypoints_per_cell as usize,
        );
        let cells = cols * rows;
        let mut cell_response = vec![0f32; cells * quota];
        let mut cell_position = vec![0usize; cells * quota];
        let mut cell_count = vec![0usize; cells];
        let threshold = self.scan_threshold;
        let (region_w, region_h) = (
            (w - 2 * margin_x) as i64,
            (h - margin_top - margin_bottom) as i64,
        );

        for y in margin_top..h - margin_bottom {
            let cell_row = ((y - margin_top) as i64 * rows as i64 / region_h) as usize * cols;
            let o = y as usize * wu;
            for x in margin_x..w - margin_x {
                let i = o + x as usize;
                let v = response[i];
                // (`!(v > threshold)` is not the same test for a NaN response; the C# skips on `v <= threshold`.)
                if v <= threshold {
                    continue;
                }

                // Strict on the earlier neighbours, non-strict on the later ones: a plateau yields one point.
                if !(v > response[i - 1]
                    && v >= response[i + 1]
                    && v > response[i - wu - 1]
                    && v > response[i - wu]
                    && v > response[i - wu + 1]
                    && v >= response[i + wu - 1]
                    && v >= response[i + wu]
                    && v >= response[i + wu + 1])
                {
                    continue;
                }

                // The patch plus the reach of the blur and of the response window must be free of holes.
                if let Some(hole) = hole {
                    if Self::touches_hole(hole, w, h, x, y, self.half + 5 + self.pre_blur_reach) {
                        continue;
                    }
                }

                let cell = cell_row + ((x - margin_x) as i64 * cols as i64 / region_w) as usize;
                let base_index = cell * quota;
                let have = cell_count[cell];
                if have == quota && v <= cell_response[base_index + quota - 1] {
                    continue;
                }

                let mut position = if have < quota { have } else { quota - 1 };
                while position > 0 && cell_response[base_index + position - 1] < v {
                    cell_response[base_index + position] = cell_response[base_index + position - 1];
                    cell_position[base_index + position] = cell_position[base_index + position - 1];
                    position -= 1;
                }

                cell_response[base_index + position] = v;
                cell_position[base_index + position] = i;
                if have < quota {
                    cell_count[cell] = have + 1;
                }
            }
        }

        let total: usize = cell_count.iter().sum();
        let mut result = EyeKeypoints::new(total);
        result.width = w;
        result.height = h;
        let max_theta = options.detection_angle_degrees * 0.5 * PI / 180.0;
        let mut kept = 0usize;

        // Adaptive threshold (conditioned pictures only): the fixed threshold when it leaves at least the target
        // number of corners inside the detection angle, otherwise the response of the target-th strongest one.
        let strong = options.response_threshold as f32;
        let mut keep = f32::NEG_INFINITY;
        let adaptive = self.keypoint_target > 0;
        let mut enough_strong = false;
        let per_cell = if options.conditioned_keypoints_per_cell > 0 {
            (options.conditioned_keypoints_per_cell as usize).min(quota)
        } else {
            quota
        };
        if adaptive {
            // "weak" = the candidates the admission of weaker corners may draw from: the strongest
            // ConditionedKeypointsPerCell of every grid cell, so that a bright part of the picture cannot take them all.
            let target = self.keypoint_target as usize;
            let mut usable: Vec<f32> = Vec::with_capacity(total);
            let mut weak: Vec<f32> = Vec::with_capacity(total);
            for c in 0..cells {
                for j in 0..cell_count[c] {
                    let i = cell_position[c * quota + j];
                    let ray = projection.try_pixel_to_ray(
                        image.to_source_x((i % wu) as f64),
                        image.to_source_y((i / wu) as f64),
                    );
                    if matches!(ray, Some((_, _, _, angle)) if angle <= max_theta) {
                        usable.push(cell_response[c * quota + j]);
                        if j < per_cell {
                            weak.push(cell_response[c * quota + j]);
                        }
                    }
                }
            }

            let strong_count = usable.iter().filter(|v| **v > strong).count();
            enough_strong = strong_count >= target;
            sort_f32(&mut weak);
            weak.reverse();
            keep = if weak.len() > target {
                weak[target - 1]
            } else {
                f32::NEG_INFINITY
            };
        }

        for c in 0..cells {
            for j in 0..cell_count[c] {
                let i = cell_position[c * quota + j];
                let (x, y) = ((i % wu) as i32, (i / wu) as i32);
                let centre = response[i];
                if adaptive
                    && !(if enough_strong {
                        centre > strong
                    } else {
                        j < per_cell && centre >= keep
                    })
                {
                    continue;
                }

                let dx = Self::parabola(response[i - 1], centre, response[i + 1]);
                let dy = Self::parabola(response[i - wu], centre, response[i + wu]);
                let (px, py) = (x as f32 + dx, y as f32 + dy);
                let (xs, ys) = (image.to_source_x(px as f64), image.to_source_y(py as f64));
                let Some((rx, ry, rz, theta)) = projection.try_pixel_to_ray(xs, ys) else {
                    continue;
                };
                if theta > max_theta {
                    continue;
                }

                let (mut d0, mut d1) = (0u64, 0u64);
                let at = |dy: i32, dx: i32| {
                    blur[(i as isize + dy as isize * wu as isize + dx as isize) as usize]
                };
                for b in 0..64 {
                    if at(self.test_dy1[b], self.test_dx1[b])
                        < at(self.test_dy2[b], self.test_dx2[b])
                    {
                        d0 |= 1u64 << b;
                    }

                    let b2 = b + 64;
                    if at(self.test_dy1[b2], self.test_dx1[b2])
                        < at(self.test_dy2[b2], self.test_dx2[b2])
                    {
                        d1 |= 1u64 << b;
                    }
                }

                result.x[kept] = px;
                result.y[kept] = py;
                result.rx[kept] = rx as f32;
                result.ry[kept] = ry as f32;
                result.rz[kept] = rz as f32;
                result.d0[kept] = d0;
                result.d1[kept] = d1;
                kept += 1;
            }
        }

        result.count = kept;
        result
    }

    /// Sub-pixel offset of a response peak from three samples. The corner response falls off like a
    /// bell curve that is narrow compared with the pixel pitch, so the fit is made on the LOGARITHM of
    /// the response (exact for a Gaussian peak of any width). Falls back to the plain parabola when a
    /// neighbour is not positive.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(crate) fn parabola(mut before: f32, mut centre: f32, mut after: f32) -> f32 {
        if before > 0.0 && after > 0.0 && centre > 0.0 {
            before = cmath::ln_f32(before);
            centre = cmath::ln_f32(centre);
            after = cmath::ln_f32(after);
        }

        let denominator = before - 2.0 * centre + after;
        if !(denominator < 0.0) {
            return 0.0;
        }

        let offset = 0.5f32 * (before - after) / denominator;
        clamp_f32(offset, -0.5, 0.5)
    }
}
