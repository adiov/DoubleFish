//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/StabilizationAnalyzer.cs.
//!
//! Image-only stabilisation analysis as described in note 05 section 4: every frame of the clip, both
//! eyes, grid-bucketed binary keypoints matched frame to frame, a staged exhaustive search for one
//! (pan, tilt, roll) per frame, component-wise summation into a path with path[0] = 0, and the
//! re-anchoring of the path every few frames against a direct long-baseline match.
//!
//! The C# parallel loops write into shared per-frame arrays; here every parallel pass returns its results in
//! index order and they are stored sequentially, which gives the same values for any thread count.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::analysis_options::{
    eligibility, AdaptedParameters, AnalysisOptions, DriftFailureBehaviour, DriftReferenceRule,
};
use crate::conditioning::{
    noise_estimator, BlockStat, InputConditioning, NoiseConditioning, NoiseEstimate,
};
use crate::conventions::motion_model;
use crate::dotnet::{compare_f64, format_r, max_f64, min_f64};
use crate::error::{invalid_data, out_of_range, StabilizerError};
use crate::frames::{luma_frames, FrameProvider, ImageGeometry, LumaImage, StereoLumaFrame};
use crate::keypoints::{EyeKeypoints, KeypointDetector};
use crate::lens_model::{EyeProjection, StereoFisheyeLens};
use crate::mat3::Mat3;
use crate::matching::{keypoint_matcher, RayPairs};
use crate::parallel::{self, CancellationToken};
use crate::rotation_solver::{MixedRange, RotationSolver, SolveLimits, SolveResult};
use crate::trajectory::{CorrectionStrength, FrameStatus, Trajectory};

/// What to analyse.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisRequest {
    /// Number of frames of the WHOLE clip. Trim points play no role (note 05, 4.1 / 5.5).
    pub frame_count: i32,
    pub fps_numerator: i32,
    pub fps_denominator: i32,

    /// Height of the full-resolution source frame (4320 for the target clip).
    pub source_height: i32,
    pub lens: StereoFisheyeLens,
    pub options: AnalysisOptions,
}

/// Progress, reported once per frame in frame order with the reference's percent formula
/// (note 05, 4.1 step 5: percent = frames done * 100 / frame count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalysisProgress {
    pub frames_done: i32,
    pub frame_count: i32,
}

impl AnalysisProgress {
    pub fn percent(&self) -> i32 {
        if self.frame_count <= 0 {
            100
        } else {
            (self.frames_done as i64 * 100 / self.frame_count as i64) as i32
        }
    }
}

/// Result of the analysis. The member documentation is in the C# source (`AnalysisResult`).
#[derive(Clone, Debug)]
pub struct AnalysisResult {
    /// The camera path (corrections all zero, strength None). Feed it to the path smoother.
    pub path: Trajectory,
    /// The parameters after the frame-rate adaptation.
    pub adapted: AdaptedParameters,
    /// The working height requested from the frame provider.
    pub working_height: i32,
    /// The frame-to-frame solver output before the drift correction, degrees; index f = motion from f-1 to f.
    /// Zero for a failed frame.
    pub chained_motion_pan: Vec<f64>,
    pub chained_motion_tilt: Vec<f64>,
    pub chained_motion_roll: Vec<f64>,
    /// Matches that entered the frame-to-frame solve (after the max_feat_num cap).
    pub match_counts: Vec<i32>,
    /// Matches within the inlier band of the final fit (0 when no solve was attempted).
    pub inlier_counts: Vec<i32>,
    /// Square root of the final score: the median ray distance of the matches, degrees. Reported for failed
    /// frames too; NaN when no solve was attempted.
    pub median_residual_degrees: Vec<f64>,
    /// Matches of the long-baseline drift solve at each drift anchor; 0 elsewhere.
    pub drift_match_counts: Vec<i32>,
    /// Median ray distance of the drift solve at each drift anchor, degrees; NaN elsewhere and when no solve was attempted.
    pub drift_median_residual_degrees: Vec<f64>,
    /// The frame each drift anchor was matched against (normally f - span); -1 elsewhere and when no frame was usable.
    pub drift_reference_frames: Vec<i32>,
    /// The largest median residual the frame-to-frame solve of each frame was allowed (radius gate, degrees).
    pub residual_limit_degrees: Vec<f64>,
    /// The same for the drift solve at each drift anchor; NaN elsewhere.
    pub drift_residual_limit_degrees: Vec<f64>,
    /// Position noise of the matches of each frame-to-frame solve, degrees, as measured.
    pub match_scatter_degrees: Vec<f64>,
    /// The same for the drift solve at each drift anchor; NaN elsewhere.
    pub drift_match_scatter_degrees: Vec<f64>,
    /// The largest value the scatter gate allowed for min(scatter, median residual) of each frame-to-frame solve.
    pub scatter_limit_degrees: Vec<f64>,
    /// The same for the drift solve at each drift anchor; NaN elsewhere.
    pub drift_scatter_limit_degrees: Vec<f64>,
    /// Mixed-motion test of each frame-to-frame solve: NaN when the test passed or no solve was attempted;
    /// otherwise the share (0..1) of the picture area whose matches agree with the reported motion.
    pub motion_agreement: Vec<f64>,
    /// The same for the drift solve at each drift anchor.
    pub drift_motion_agreement: Vec<f64>,
    /// Which picture the frame-to-frame solve of each frame used: -1 the plain picture, otherwise the index into
    /// `conditioning_settings`.
    pub conditioning_index: Vec<i32>,
    /// The same for the drift solve at each drift anchor (-1 elsewhere too).
    pub drift_conditioning_index: Vec<i32>,
    /// Every pedestal / pre-blur setting that the analysis prepared, in the order of first use.
    pub conditioning_settings: Vec<InputConditioning>,
    /// Summary: the first setting under which a solve used the conditioned picture, or, when no solve did, an
    /// inactive one that still carries the noise measurement of the first frames.
    pub conditioning: InputConditioning,
    pub elapsed: Duration,
    pub threads: i32,
}

/// Automatic conditioning works in blocks of this many frames (fixed, so that the result does not depend on the
/// thread count). The pictures of one block are held in memory until the block is solved, because whether a
/// frame pair needs the conditioned picture (or, while conditioning, the plain one) is known only after its solve.
pub const CONDITIONING_BLOCK_FRAMES: i32 = 16;

const DEG: f64 = PI / 180.0;

#[derive(Clone)]
struct KeySet {
    left: Arc<EyeKeypoints>,
    right: Arc<EyeKeypoints>,
}

impl KeySet {
    fn empty() -> KeySet {
        KeySet {
            left: Arc::new(EyeKeypoints::empty()),
            right: Arc::new(EyeKeypoints::empty()),
        }
    }

    fn any(&self) -> bool {
        self.left.count > 0 || self.right.count > 0
    }
}

#[derive(Clone)]
struct FrameKeypoints {
    plain: Option<KeySet>,
    conditioned: Option<KeySet>,
    conditioned_id: i32,
    left_geometry: ImageGeometry,
    right_geometry: ImageGeometry,
    left_width: i32,
    left_height: i32,
    right_width: i32,
    right_height: i32,
    present: bool,
}

impl FrameKeypoints {
    fn new() -> FrameKeypoints {
        FrameKeypoints {
            plain: None,
            conditioned: None,
            conditioned_id: -1,
            left_geometry: ImageGeometry::default(),
            right_geometry: ImageGeometry::default(),
            left_width: 0,
            left_height: 0,
            right_width: 0,
            right_height: 0,
            present: false,
        }
    }

    fn conditioned_as(&self, id: i32) -> Option<&KeySet> {
        if self.conditioned_id == id {
            self.conditioned.as_ref()
        } else {
            None
        }
    }

    fn has_keypoints(&self) -> bool {
        self.plain.as_ref().is_some_and(KeySet::any)
            || self.conditioned.as_ref().is_some_and(KeySet::any)
    }
}

/// One solve and what is needed to judge it.
#[derive(Clone, Copy)]
struct Solved {
    result: SolveResult,
    pixel_angle: f64,
    /// Index of the conditioning setting of the pictures; -1 = plain.
    setting: i32,
}

impl Solved {
    fn scatter_pixels(&self) -> f64 {
        if self.pixel_angle > 0.0 && !self.result.scatter_degrees.is_nan() {
            self.result.scatter_degrees * (PI / 180.0) / self.pixel_angle
        } else {
            f64::INFINITY
        }
    }

    fn error(&self) -> f64 {
        if self.result.ok {
            RotationSolver::estimated_error(self.result.scatter_degrees, self.result.matches)
        } else {
            f64::INFINITY
        }
    }

    fn healthy(&self, options: &AnalysisOptions) -> bool {
        self.result.ok
            && self.scatter_pixels() <= options.probe_healthy_scatter_pixels
            && self.error() <= options.max_motion_error_degrees
    }

    /// The stricter rule for a drift anchor: scatter within `anchor_healthy_scatter_pixels` plus the allowance
    /// per degree turned that the scatter gate has too (a patch that moved far across the fisheye picture is
    /// located less exactly, with any picture).
    fn anchor_healthy(&self, options: &AnalysisOptions) -> bool {
        let r = &self.result;
        let turned = (r.pan * r.pan + r.tilt * r.tilt + r.roll * r.roll).sqrt();
        let limit = options.anchor_healthy_scatter_pixels * self.pixel_angle / (PI / 180.0)
            + options.scatter_allowance_per_degree * turned;
        self.healthy(options) && r.scatter_degrees <= limit
    }

    fn is_ok(solved: &Option<Solved>) -> bool {
        solved.is_some_and(|s| s.result.ok)
    }
}

/// The plain picture when its matches are tight; otherwise the conditioned one when its solve passed and
/// promises the smaller error; otherwise whatever there is.
fn choose(
    plain: Option<Solved>,
    conditioned: Option<Solved>,
    options: &AnalysisOptions,
) -> (Option<Solved>, bool) {
    if plain.is_some_and(|p| p.healthy(options)) {
        return (plain, false);
    }

    if let Some(c) = conditioned {
        if c.result.ok && plain.is_none_or(|q| !q.result.ok || c.error() < q.error()) {
            return (conditioned, true);
        }
    }

    if plain.is_some() {
        (plain, false)
    } else {
        (conditioned, conditioned.is_some())
    }
}

fn measure_noise(
    frames: &[Option<StereoLumaFrame>],
    threads: usize,
) -> (Option<NoiseEstimate>, Vec<f32>) {
    let mut pictures: Vec<&LumaImage> = Vec::new();
    for frame in frames.iter().flatten() {
        pictures.push(&frame.left);
        pictures.push(&frame.right);
    }

    // Per picture in parallel, pooled in picture order: the same lists as a plain loop would give.
    let parts = parallel::map(pictures.len(), threads.max(1), |i| {
        let mut noisy: Vec<BlockStat> = Vec::new();
        let mut means: Vec<f32> = Vec::new();
        noise_estimator::measure(pictures[i], &mut noisy, &mut means);
        (noisy, means)
    });
    let mut noisy: Vec<BlockStat> = Vec::new();
    let mut means: Vec<f32> = Vec::new();
    for (part_noisy, part_means) in parts {
        noisy.extend(part_noisy);
        means.extend(part_means);
    }

    (
        noise_estimator::fit(&noisy, &means, pictures.len() as i32),
        means,
    )
}

/// The conditioning that the noise of the given pictures calls for: noise measured from both eyes of every
/// frame that is not `None`, pooled; pedestal and pre-blur derived from it. Returns a conditioning that changes
/// nothing when the pictures are clean or do not allow a measurement. [`analyze`] measures the first
/// `noise_estimation_frames` frames of a clip like this (and later frames again) but applies the result only to
/// frame pairs whose plain picture is seen to fail; this function does not test anything.
pub fn measure_conditioning(
    frames: &[Option<StereoLumaFrame>],
    options: &AnalysisOptions,
) -> Result<InputConditioning, StabilizerError> {
    options.validate()?;
    Ok(measure_conditioning_with(frames, options, 1))
}

fn measure_conditioning_with(
    frames: &[Option<StereoLumaFrame>],
    options: &AnalysisOptions,
    threads: usize,
) -> InputConditioning {
    let (noise, means) = measure_noise(frames, threads);
    match noise {
        None => InputConditioning {
            mode: NoiseConditioning::Automatic,
            ..InputConditioning::default()
        },
        Some(noise) => noise_estimator::derive(&noise, &means, options),
    }
}

/// What does not change during one analysis.
struct Context<'a> {
    options: &'a AnalysisOptions,
    adapted: &'a AdaptedParameters,
    projection_left: EyeProjection,
    projection_right: EyeProjection,
    solver: RotationSolver,
    working_height: i32,
    short_limit: f64,
    long_limit: f64,
    short_range: MixedRange,
    long_range: MixedRange,
}

impl Context<'_> {
    /// Search radius of the matcher in working pixels, and the same radius as an angle:
    /// (radius x, radius y, radius in degrees, pixel angle).
    fn radius(
        &self,
        keys: &EyeKeypoints,
        geometry: ImageGeometry,
        projection: &EyeProjection,
        limit_degrees: f64,
    ) -> (f64, f64, f64, f64) {
        let options = self.options;
        let pixels_per_radian = projection.pixels_per_radian_at_center() / geometry.scale;
        let radius = options.match_radius_factor * limit_degrees * DEG * pixels_per_radian;
        let rx = min_f64(radius, options.max_vector_ratio_h * keys.width as f64);
        let ry = min_f64(radius, options.max_vector_ratio_v * keys.height as f64);
        (
            rx,
            ry,
            min_f64(rx, ry) / pixels_per_radian / DEG,
            1.0 / pixels_per_radian,
        )
    }

    /// (pairs, residual limit in degrees, pixel angle, scatter limit in degrees).
    fn match_both(
        &self,
        from: &KeySet,
        to: &KeySet,
        geometry: &FrameKeypoints,
        prediction: Option<&Mat3>,
        limit_degrees: f64,
    ) -> (RayPairs, f64, f64, f64) {
        let options = self.options;
        let mut pairs = RayPairs::new();
        let (mut radius_degrees, mut pixel_angle) = (f64::INFINITY, 0.0);
        if to.left.count > 0 {
            let (rx, ry, rd, pa) = self.radius(
                &to.left,
                geometry.left_geometry,
                &self.projection_left,
                limit_degrees,
            );
            pairs.current_eye = 0;
            keypoint_matcher::match_keypoints(
                &from.left,
                &to.left,
                geometry.left_geometry,
                &self.projection_left,
                prediction,
                rx,
                ry,
                options,
                &mut pairs,
            );
            radius_degrees = min_f64(radius_degrees, rd);
            pixel_angle = max_f64(pixel_angle, pa);
        }

        if to.right.count > 0 {
            let (rx, ry, rd, pa) = self.radius(
                &to.right,
                geometry.right_geometry,
                &self.projection_right,
                limit_degrees,
            );
            pairs.current_eye = 1;
            keypoint_matcher::match_keypoints(
                &from.right,
                &to.right,
                geometry.right_geometry,
                &self.projection_right,
                prediction,
                rx,
                ry,
                options,
                &mut pairs,
            );
            radius_degrees = min_f64(radius_degrees, rd);
            pixel_angle = max_f64(pixel_angle, pa);
        }

        pairs.thin(options.max_features);
        (
            pairs,
            options.max_residual_to_radius_ratio * radius_degrees,
            pixel_angle,
            options.max_scatter_pixels * pixel_angle / DEG,
        )
    }

    fn solve_short(&self, from: &KeySet, to: &KeySet, geometry: &FrameKeypoints) -> Solved {
        let (pairs, limit, pixel_angle, pixel_limit) =
            self.match_both(from, to, geometry, None, self.short_limit);
        let limits = SolveLimits {
            residual_limit_degrees: limit,
            pixel_angle_radians: pixel_angle,
            scatter_limit_base_degrees: pixel_limit,
            error_limit_degrees: self.options.max_motion_error_degrees,
            mixed_range: Some(self.short_range),
        };
        Solved {
            result: self
                .solver
                .solve(&pairs, &self.adapted.stages, 0.0, 0.0, 0.0, &limits),
            pixel_angle,
            setting: -1,
        }
    }

    fn solve_long(
        &self,
        from: &KeySet,
        to: &KeySet,
        geometry: &FrameKeypoints,
        cp: f64,
        ct: f64,
        cr: f64,
    ) -> Solved {
        let options = self.options;
        let prediction = options
            .predict_long_match
            .then(|| motion_model::previous_to_current(cp, ct, cr, Some(&options.conventions)));
        let (pairs, limit, pixel_angle, pixel_limit) =
            self.match_both(from, to, geometry, prediction.as_ref(), self.long_limit);
        let limits = SolveLimits {
            residual_limit_degrees: limit,
            pixel_angle_radians: pixel_angle,
            scatter_limit_base_degrees: pixel_limit,
            error_limit_degrees: options.max_motion_error_degrees,
            mixed_range: Some(self.long_range),
        };
        Solved {
            result: self
                .solver
                .solve(&pairs, &self.adapted.long_stages, cp, ct, cr, &limits),
            pixel_angle,
            setting: -1,
        }
    }

    fn detect(&self, frame: &StereoLumaFrame, detector: &KeypointDetector) -> KeySet {
        if frame.left.height == self.working_height && frame.right.height == self.working_height {
            KeySet {
                left: Arc::new(detector.detect(&frame.left, &self.projection_left)),
                right: Arc::new(detector.detect(&frame.right, &self.projection_right)),
            }
        } else {
            KeySet::empty()
        }
    }

    fn in_buffer(&self, keys: &FrameKeypoints) -> bool {
        keys.present
            && (self.options.drift_reference == DriftReferenceRule::BufferedFrames
                || keys.has_keypoints())
    }
}

/// The pictures of the provider must have the requested height and the shrink factor of the
/// request, and the same placement in every frame; anything else would be matched as garbage.
fn check_geometry(
    frame: usize,
    keys: &FrameKeypoints,
    reference: &FrameKeypoints,
    reference_frame: usize,
    working_height: i32,
    shrink: i32,
) -> Result<(), StabilizerError> {
    let eye = |name: &str,
               width: i32,
               height: i32,
               geometry: ImageGeometry,
               reference_width: i32,
               reference: ImageGeometry|
     -> Result<(), StabilizerError> {
        if height != working_height || (geometry.scale - shrink as f64).abs() > 1e-9 {
            return invalid_data(format!(
                "Frame {frame}: the {name} eye image is {width}x{height} with scale {}; the analysis asked for height {working_height} (scale {shrink}).",
                format_r(geometry.scale)
            ));
        }

        if width != reference_width || geometry != reference {
            return invalid_data(format!(
                "Frame {frame}: the {name} eye image ({width} wide, origin {}, {}) differs from frame {reference_frame} ({reference_width} wide, origin {}, {}).",
                format_r(geometry.origin_x),
                format_r(geometry.origin_y),
                format_r(reference.origin_x),
                format_r(reference.origin_y)
            ));
        }

        Ok(())
    };

    eye(
        "left",
        keys.left_width,
        keys.left_height,
        keys.left_geometry,
        reference.left_width,
        reference.left_geometry,
    )?;
    eye(
        "right",
        keys.right_width,
        keys.right_height,
        keys.right_geometry,
        reference.right_width,
        reference.right_geometry,
    )
}

/// `values.SelectMany(f => new[] { f - 1, f }).Distinct()`: in order of first appearance.
fn frames_of_pairs(pairs: &[usize]) -> Vec<usize> {
    let mut frames: Vec<usize> = Vec::new();
    for &f in pairs {
        for frame in [f - 1, f] {
            if !frames.contains(&frame) {
                frames.push(frame);
            }
        }
    }

    frames
}

/// The pair with the median expected error.
fn median(values: &mut [(f64, f64)]) -> (f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }

    // (pixels, error) sorted by error, then pixels: equal keys are equal pairs, so any sort gives the same list.
    values.sort_by(|a, b| {
        if a.1 != b.1 {
            compare_f64(a.1, b.1)
        } else {
            compare_f64(a.0, b.0)
        }
    });
    values[values.len() / 2]
}

/// What one drift anchor found.
struct AnchorOutcome {
    drift_reference: Option<usize>,
    made: Option<(KeySet, i32)>,
    wanted: bool,
    solved: Option<(i32, SolveResult)>,
}

/// Runs the analysis. Deterministic: the result does not depend on `max_threads` or on thread timing.
/// `progress` is invoked on the calling thread, once per frame, in frame order; because frames are processed in
/// batches (16 frames with automatic conditioning, otherwise max(4, 2 * threads)), the calls for one batch
/// arrive together when that batch is finished.
///
/// Errors: [`StabilizerError::Canceled`] when `cancellation` is cancelled; [`StabilizerError::ClipTooShort`]
/// when the clip is not longer than 10 seconds (unless the rule is switched off); an argument error for
/// unusable request values; [`StabilizerError::InvalidData`] when the provider returns pictures of the wrong
/// size. An error returned by the provider is passed on unchanged in [`StabilizerError::Provider`]; when
/// several frames fail, the one of the lowest frame reached.
pub fn analyze(
    request: &AnalysisRequest,
    provider: &FrameProvider<'_>,
    mut progress: Option<&mut dyn FnMut(AnalysisProgress)>,
    cancellation: Option<&CancellationToken>,
) -> Result<AnalysisResult, StabilizerError> {
    let options = &request.options;
    options.validate()?;
    if request.frame_count <= 0 {
        return out_of_range("FrameCount must be positive. (Parameter 'request')");
    }

    let n = request.frame_count as usize;
    if request.source_height <= 0 {
        return out_of_range("SourceHeight must be positive. (Parameter 'request')");
    }

    if request.fps_numerator <= 0 || request.fps_denominator <= 0 {
        return out_of_range("The frame rate must be positive. (Parameter 'request')");
    }

    if options.enforce_minimum_length
        && !eligibility::is_long_enough(n as i64, request.fps_numerator, request.fps_denominator)?
    {
        return Err(StabilizerError::ClipTooShort(format!(
            "The clip has {n} frames; stabilisation needs more than {} (longer than 10 seconds).",
            10 * eligibility::ceiling_fps(request.fps_numerator, request.fps_denominator)?
        )));
    }

    let check_cancelled = || cancellation.map_or(Ok(()), CancellationToken::check);
    check_cancelled()?;
    let watch = Instant::now();
    let fps = request.fps_numerator as f64 / request.fps_denominator as f64;
    let adapted = AdaptedParameters::compute(options, fps)?;
    let shrink = luma_frames::shrink_factor(request.source_height, options.base_height);
    let working_height = luma_frames::working_height(request.source_height, options.base_height);
    let processors = std::thread::available_parallelism().map_or(1, |p| p.get()) as i32;
    let threads_i32 = options.max_threads.max(1).min(processors);
    let threads = threads_i32 as usize;
    let span = adapted.drift_span.max(0) as usize;
    let automatic = options.conditioning == NoiseConditioning::Automatic;
    let batch = if automatic {
        CONDITIONING_BLOCK_FRAMES as usize
    } else {
        4.max(threads * 2)
    };
    let interval = options.plain_probe_interval_frames as i64;
    let noise_frames = options.noise_estimation_frames as usize;

    let context = Context {
        options,
        adapted: &adapted,
        projection_left: EyeProjection::new(&request.lens.left)?,
        projection_right: EyeProjection::new(&request.lens.right)?,
        solver: RotationSolver::new(options),
        working_height,
        short_limit: adapted.max_det_pan + adapted.max_det_tilt + adapted.max_det_roll,
        long_limit: adapted.max_det_pan_long
            + adapted.max_det_tilt_long
            + adapted.max_det_roll_long,
        // How far the area-majority solve may lie from the start: what the staged search itself can reach
        // frame to frame, the whole long detection range around the chained motion for a drift anchor.
        short_range: MixedRange {
            pan: adapted.stages.iter().map(|s| s.pan_range).sum(),
            tilt: adapted.stages.iter().map(|s| s.tilt_range).sum(),
            roll: adapted.stages.iter().map(|s| s.roll_range).sum(),
        },
        long_range: MixedRange {
            pan: adapted.max_det_pan_long,
            tilt: adapted.max_det_tilt_long,
            roll: adapted.max_det_roll_long,
        },
    };
    let context = &context;

    let mut store: Vec<Option<FrameKeypoints>> = vec![None; n];
    let (mut m_pan, mut m_tilt, mut m_roll) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    let (mut d_pan, mut d_tilt, mut d_roll) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    let mut long_ok = vec![false; n];
    let mut status = vec![FrameStatus::OK; n];
    let (mut matches, mut inliers, mut drift_matches) =
        (vec![0i32; n], vec![0i32; n], vec![0i32; n]);
    let (mut drift_reference, mut conditioning_index, mut drift_conditioning_index) =
        (vec![-1i32; n], vec![-1i32; n], vec![-1i32; n]);
    let nan = || vec![f64::NAN; n];
    let (mut residual, mut drift_residual, mut residual_limit, mut drift_residual_limit) =
        (nan(), nan(), nan(), nan());
    let (mut scatter, mut drift_scatter, mut scatter_limit, mut drift_scatter_limit) =
        (nan(), nan(), nan(), nan());
    let (mut agreement, mut drift_agreement) = (nan(), nan());
    let mut geometry_reference: Option<(FrameKeypoints, usize)> = None;

    // ---- conditioning state ----
    // Off: the plain picture only. Fixed: one conditioned picture only. Automatic: per block of 16 frames one
    // of the two is made for every frame ("first" picture); the other one is made for the frames of the pairs
    // that need it, from the pictures of the block, which are held until the block is solved.
    let plain_detector = KeypointDetector::new(options, Some(&InputConditioning::none()))?;
    let plain_detector = &plain_detector;
    let mut settings: Vec<InputConditioning> = Vec::new();
    let mut detectors: Vec<KeypointDetector> = Vec::new();
    let mut setting_used: Vec<bool> = Vec::new();
    let mut current: i32 = -1; // index into settings of the pedestal / pre-blur in use, -1 = none yet
    let mut conditioned_first = false; // automatic: which picture the coming block makes for every frame
    let mut first_measurement: Option<InputConditioning> = None;
    let mut measured_at: i64 = (i32::MIN / 2) as i64; // block start at the last noise measurement for a new setting
    let mut measure_now = false; // measure again at the next need, whatever the interval
    let mut anchor_wanted_at: i64 = (i32::MIN / 2) as i64; // block start when a drift anchor last wanted the conditioned picture
    let mut plain_probe: Vec<(f64, f64)> = Vec::new();
    let mut conditioned_probe: Vec<(f64, f64)> = Vec::new();

    fn add_setting(
        setting: InputConditioning,
        options: &AnalysisOptions,
        settings: &mut Vec<InputConditioning>,
        detectors: &mut Vec<KeypointDetector>,
        setting_used: &mut Vec<bool>,
    ) -> Result<i32, StabilizerError> {
        detectors.push(KeypointDetector::new(options, Some(&setting))?);
        settings.push(setting);
        setting_used.resize(settings.len(), false);
        Ok(settings.len() as i32 - 1)
    }

    // A setting whose pre-blur was found too weak is followed by settings with the same factor on the blur.
    let mut escalation = 1.0f64;
    let mut escalate_from: i64 = 0; // no escalation is tried before this frame (after one that did not help)
    let escalated = |measured: InputConditioning, escalation: f64| -> InputConditioning {
        if escalation == 1.0 || !measured.active() {
            measured
        } else {
            let blur = min_f64(
                measured.blur_sigma * escalation,
                max_f64(measured.blur_sigma, options.max_escalated_blur_sigma),
            );
            noise_estimator::with_blur(&measured, blur, options)
        }
    };

    let differs = |fresh: &InputConditioning, old: &InputConditioning| -> bool {
        fn apart(a: f64, b: f64, ratio: f64) -> bool {
            (a > 0.0) != (b > 0.0) || (a > 0.0 && (a > b * ratio || b > a * ratio))
        }

        let ratio = options.conditioning_change_ratio;
        apart(fresh.blur_sigma, old.blur_sigma, ratio)
            || apart(fresh.pedestal, old.pedestal, ratio * ratio)
    };

    let provide = |f: usize| -> Result<Option<StereoLumaFrame>, StabilizerError> {
        provider(f as i32, working_height).map_err(StabilizerError::Provider)
    };

    let mut early: Vec<Option<StereoLumaFrame>> = Vec::new();
    if options.conditioning == NoiseConditioning::Fixed {
        // The noise of the first frames sets the floor of the adaptive response threshold, as in automatic
        // mode, so that Fixed with the values Automatic chose behaves like Automatic. Each frame is still
        // asked for exactly once.
        early = parallel::run(0, n.min(noise_frames), threads, cancellation, provide)?;
        let (noise, means) = measure_noise(&early, threads);
        current = add_setting(
            noise_estimator::derive_fixed(
                noise.as_ref(),
                &means,
                options,
                options.fixed_pedestal,
                options.fixed_blur_sigma,
            ),
            options,
            &mut settings,
            &mut detectors,
            &mut setting_used,
        )?;
        conditioned_first = true;
    }

    let mut held: Vec<Option<StereoLumaFrame>> = vec![None; if automatic { batch } else { 0 }];
    let mut held_previous: Option<StereoLumaFrame> = None; // automatic: the picture of the last frame of the previous block
    let tail: Option<usize> =
        (options.anchor_clip_end && span > 0 && n - 1 > span && !(n - 1).is_multiple_of(span))
            .then(|| n - 1);
    let last_regular_anchor = (n - 1).checked_div(span).map_or(0, |spans| spans * span);

    let mut begin = 0usize;
    while begin < n {
        let end = n.min(begin + batch);
        let count = end - begin;
        let block_conditioned_first = conditioned_first;
        let block_setting = current;
        let probe_block = automatic && block_conditioned_first && begin as i64 % interval == 0;
        let block_anchors_conditioned = automatic
            && block_setting >= 0
            && span > 0
            && begin as i64 - anchor_wanted_at < interval;

        // 1. Keypoints of every frame of the batch (pure function of the frame and of the state at the block start).
        {
            let early = &early;
            let block_detector = (block_setting >= 0).then(|| &detectors[block_setting as usize]);
            let produced = parallel::run(begin, end, threads, cancellation, |f| {
                let mut keys = FrameKeypoints::new();
                let frame = if f < early.len() {
                    early[f].clone()
                } else {
                    provide(f)?
                };
                if let Some(frame) = &frame {
                    keys.present = true;
                    keys.left_geometry = frame.left.geometry();
                    keys.right_geometry = frame.right.geometry();
                    (keys.left_width, keys.left_height) = (frame.left.width, frame.left.height);
                    (keys.right_width, keys.right_height) = (frame.right.width, frame.right.height);
                    if block_conditioned_first {
                        let detector = block_detector
                            .expect("a setting exists when the conditioned picture comes first");
                        keys.conditioned = Some(context.detect(frame, detector));
                        keys.conditioned_id = block_setting;
                        if probe_block && f - begin < noise_frames {
                            keys.plain = Some(context.detect(frame, plain_detector));
                        }
                    } else {
                        keys.plain = Some(context.detect(frame, plain_detector));

                        // Once a setting exists (the clip is noisy), the frames that drift anchors use also get
                        // the conditioned picture: a long-baseline match of noisy plain pictures is the first to fail.
                        if block_anchors_conditioned
                            && (f % span == 0
                                || Some(f) == tail
                                || tail.is_some_and(|t| f + span == t))
                        {
                            let detector =
                                block_detector.expect("checked by block_anchors_conditioned");
                            keys.conditioned = Some(context.detect(frame, detector));
                            keys.conditioned_id = block_setting;
                        }
                    }
                }

                Ok((keys, frame))
            })?;
            for (offset, (keys, frame)) in produced.into_iter().enumerate() {
                if automatic {
                    held[offset] = frame;
                }

                store[begin + offset] = Some(keys);
            }
        }

        early.clear();

        for f in begin..end {
            let keys = store[f].as_ref().expect("made above");
            if keys.present {
                let (reference, reference_frame) =
                    geometry_reference.get_or_insert_with(|| (keys.clone(), f));
                check_geometry(f, keys, reference, *reference_frame, working_height, shrink)?;
            }
        }

        // The noise of the first frames of the clip: reported, and the first setting when one is needed.
        if automatic && begin == 0 {
            first_measurement = Some(measure_conditioning_with(
                &held[..count.min(noise_frames)],
                options,
                threads,
            ));
        }

        // The picture of a frame of this block, or of the last frame of the block before.
        macro_rules! picture {
            ($f:expr) => {{
                let f: usize = $f;
                if !automatic {
                    None
                } else if f >= begin {
                    held[f - begin].as_ref()
                } else if f + 1 == begin {
                    held_previous.as_ref()
                } else {
                    None
                }
            }};
        }

        macro_rules! keys {
            ($f:expr) => {
                store[$f]
                    .as_ref()
                    .expect("the frames of the batch and of one span before it are kept")
            };
        }

        // 2. Frame-to-frame motion (pure function of two frames' keypoints) with the first picture.
        let first_pair = begin.max(1);
        let mut plain_solve: Vec<Option<Solved>> = vec![None; count];
        let mut conditioned_solve: Vec<Option<Solved>> = vec![None; count];
        {
            let store = &store;
            let solved = parallel::run(first_pair, end, threads, cancellation, |f| {
                let (previous, now) = (
                    store[f - 1].as_ref().expect("kept"),
                    store[f].as_ref().expect("kept"),
                );
                if !previous.present || !now.present {
                    return Ok((None, None));
                }

                let mut plain = None;
                if let (Some(p0), Some(p1)) = (&previous.plain, &now.plain) {
                    plain = Some(context.solve_short(p0, p1, now));
                }

                let mut conditioned = None;
                if block_setting >= 0 {
                    if let (Some(c0), Some(c1)) = (
                        previous.conditioned_as(block_setting),
                        now.conditioned_as(block_setting),
                    ) {
                        conditioned = Some(Solved {
                            setting: block_setting,
                            ..context.solve_short(c0, c1, now)
                        });
                    }
                }

                Ok((plain, conditioned))
            })?;
            for (offset, (plain, conditioned)) in solved.into_iter().enumerate() {
                plain_solve[first_pair - begin + offset] = plain;
                conditioned_solve[first_pair - begin + offset] = conditioned;
            }
        }

        if automatic {
            let usable = |store: &[Option<FrameKeypoints>], f: usize| {
                store[f - 1].as_ref().is_some_and(|k| k.present)
                    && store[f].as_ref().is_some_and(|k| k.present)
            };

            // 2a. The other picture for the pairs whose first picture did not do.
            let want_conditioned: Vec<usize> = if block_conditioned_first {
                Vec::new()
            } else {
                (first_pair..end)
                    .filter(|&f| {
                        usable(&store, f)
                            && conditioned_solve[f - begin].is_none()
                            && !plain_solve[f - begin].is_some_and(|p| p.healthy(options))
                    })
                    .collect()
            };
            if !want_conditioned.is_empty() {
                // Which pedestal and pre-blur: the one in use; before the first use, or when the last measurement
                // is old, the noise is measured (again) on the frames that need it.
                if measure_now || begin as i64 - measured_at >= interval {
                    let mut fresh = match &first_measurement {
                        // the frames that need it are the ones measured already
                        Some(first)
                            if begin == 0
                                && want_conditioned[0] < noise_frames
                                && first.noise.is_some() =>
                        {
                            first.clone()
                        }
                        _ => {
                            let from = want_conditioned[0];
                            let pictures: Vec<Option<StereoLumaFrame>> = (from..end)
                                .filter_map(|f| picture!(f).cloned())
                                .take(if current < 0 { noise_frames } else { 1 })
                                .map(Some)
                                .collect();
                            measure_conditioning_with(&pictures, options, threads)
                        }
                    };

                    measured_at = begin as i64;
                    measure_now = false;

                    fresh = escalated(fresh, escalation);
                    if fresh.active()
                        && (current < 0 || differs(&fresh, &settings[current as usize]))
                    {
                        current = add_setting(
                            fresh,
                            options,
                            &mut settings,
                            &mut detectors,
                            &mut setting_used,
                        )?;
                    }
                }

                if current >= 0 {
                    let id = current;
                    let detector = &detectors[id as usize];
                    let frames: Vec<usize> = frames_of_pairs(&want_conditioned)
                        .into_iter()
                        .filter(|&f| keys!(f).conditioned_as(id).is_none() && picture!(f).is_some())
                        .collect();
                    let detected = parallel::run(0, frames.len(), threads, cancellation, |i| {
                        Ok(context.detect(picture!(frames[i]).expect("filtered above"), detector))
                    })?;
                    for (i, key_set) in detected.into_iter().enumerate() {
                        let keys = store[frames[i]].as_mut().expect("kept");
                        keys.conditioned = Some(key_set);
                        keys.conditioned_id = id;
                    }

                    let store_ref = &store;
                    let solved =
                        parallel::run(0, want_conditioned.len(), threads, cancellation, |i| {
                            let f = want_conditioned[i];
                            let (previous, now) = (
                                store_ref[f - 1].as_ref().expect("kept"),
                                store_ref[f].as_ref().expect("kept"),
                            );
                            Ok(
                                match (previous.conditioned_as(id), now.conditioned_as(id)) {
                                    (Some(c0), Some(c1)) => Some(Solved {
                                        setting: id,
                                        ..context.solve_short(c0, c1, now)
                                    }),
                                    _ => None,
                                },
                            )
                        })?;
                    for (i, solve) in solved.into_iter().enumerate() {
                        if solve.is_some() {
                            conditioned_solve[want_conditioned[i] - begin] = solve;
                        }
                    }
                }
            }

            // The last frame of the previous block may have no conditioned picture, or one made with another
            // setting: it is made again from its held picture so that the pair across the block border can be solved.
            if block_conditioned_first
                && begin > 0
                && usable(&store, begin)
                && keys!(begin - 1).conditioned_as(block_setting).is_none()
            {
                if let Some(previous_picture) = &held_previous {
                    let made = context.detect(previous_picture, &detectors[block_setting as usize]);
                    let previous = store[begin - 1].as_mut().expect("kept");
                    previous.conditioned = Some(made.clone());
                    previous.conditioned_id = block_setting;
                    let now = keys!(begin);
                    if let Some(c1) = now.conditioned_as(block_setting) {
                        conditioned_solve[0] = Some(Solved {
                            setting: block_setting,
                            ..context.solve_short(&made, c1, now)
                        });
                    }
                }
            }

            let want_plain: Vec<usize> = if block_conditioned_first {
                (first_pair..end)
                    .filter(|&f| {
                        usable(&store, f)
                            && plain_solve[f - begin].is_none()
                            && !Solved::is_ok(&conditioned_solve[f - begin])
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if !want_plain.is_empty() {
                let frames: Vec<usize> = frames_of_pairs(&want_plain)
                    .into_iter()
                    .filter(|&f| keys!(f).plain.is_none() && picture!(f).is_some())
                    .collect();
                let detected =
                    parallel::run(0, frames.len(), threads, cancellation, |i| {
                        Ok(context
                            .detect(picture!(frames[i]).expect("filtered above"), plain_detector))
                    })?;
                for (i, key_set) in detected.into_iter().enumerate() {
                    store[frames[i]].as_mut().expect("kept").plain = Some(key_set);
                }

                let store_ref = &store;
                let solved = parallel::run(0, want_plain.len(), threads, cancellation, |i| {
                    let f = want_plain[i];
                    let (previous, now) = (
                        store_ref[f - 1].as_ref().expect("kept"),
                        store_ref[f].as_ref().expect("kept"),
                    );
                    Ok(match (&previous.plain, &now.plain) {
                        (Some(p0), Some(p1)) => Some(context.solve_short(p0, p1, now)),
                        _ => None,
                    })
                })?;
                for (i, solve) in solved.into_iter().enumerate() {
                    if solve.is_some() {
                        plain_solve[want_plain[i] - begin] = solve;
                    }
                }
            }

            // 2a'. Neither picture gives a solve for most pairs of the block: a dark scene of soft texture
            //      (no corners that stand out of the noise) needs a stronger pre-blur than the noise level alone
            //      calls for. The blur is doubled, at most twice, and kept when most of those pairs then solve.
            if current >= 0
                && begin as i64 >= escalate_from
                && options.max_escalated_blur_sigma > settings[current as usize].blur_sigma * 1.01
            {
                let failing: Vec<usize> = (first_pair..end)
                    .filter(|&f| {
                        usable(&store, f)
                            && !Solved::is_ok(&plain_solve[f - begin])
                            && !Solved::is_ok(&conditioned_solve[f - begin])
                    })
                    .collect();
                if failing.len() * 2 > (first_pair..end).filter(|&f| usable(&store, f)).count() {
                    let mut accepted = false;
                    let mut factor = escalation;
                    let mut basis = settings[current as usize].clone();
                    let frames: Vec<usize> = frames_of_pairs(&failing)
                        .into_iter()
                        .filter(|&f| picture!(f).is_some())
                        .collect();
                    let mut step = 0;
                    while step < 2 && !accepted {
                        step += 1;
                        let blur =
                            min_f64(basis.blur_sigma * 2.0, options.max_escalated_blur_sigma);
                        #[allow(clippy::neg_cmp_op_on_partial_ord)]
                        if !(blur > basis.blur_sigma * 1.01) {
                            break;
                        }

                        factor *= blur / basis.blur_sigma;
                        basis = noise_estimator::with_blur(&basis, blur, options);
                        let id = add_setting(
                            basis.clone(),
                            options,
                            &mut settings,
                            &mut detectors,
                            &mut setting_used,
                        )?;
                        let detector = &detectors[id as usize];
                        let key_sets =
                            parallel::run(0, frames.len(), threads, cancellation, |i| {
                                Ok(context
                                    .detect(picture!(frames[i]).expect("filtered above"), detector))
                            })?;
                        let by_frame: HashMap<usize, &KeySet> =
                            frames.iter().copied().zip(key_sets.iter()).collect();

                        let store_ref = &store;
                        let solves = parallel::run(0, failing.len(), threads, cancellation, |i| {
                            let f = failing[i];
                            Ok(match (by_frame.get(&(f - 1)), by_frame.get(&f)) {
                                (Some(c0), Some(c1)) => Some(Solved {
                                    setting: id,
                                    ..context.solve_short(
                                        c0,
                                        c1,
                                        store_ref[f].as_ref().expect("kept"),
                                    )
                                }),
                                _ => None,
                            })
                        })?;
                        if solves.iter().filter(|s| Solved::is_ok(s)).count() * 2 > failing.len() {
                            accepted = true;
                            current = id;
                            escalation = factor;
                            for (i, key_set) in key_sets.iter().enumerate() {
                                let keys = store[frames[i]].as_mut().expect("kept");
                                keys.conditioned = Some(key_set.clone());
                                keys.conditioned_id = id;
                            }

                            for (i, solve) in solves.iter().enumerate() {
                                if solve.is_some() {
                                    conditioned_solve[failing[i] - begin] = *solve;
                                }
                            }
                        }
                    }

                    if !accepted {
                        escalate_from = begin as i64 + interval;
                    }
                }
            }
        }

        // 2b. The result of every pair.
        let (mut decided, mut chose_conditioned, mut probes, mut healthy_probes, mut both_failed) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for f in first_pair..end {
            let (plain, conditioned) = (plain_solve[f - begin], conditioned_solve[f - begin]);
            if let Some(pp) = plain {
                plain_probe.push((pp.scatter_pixels(), pp.error()));
                if probe_block && f - begin < noise_frames {
                    probes += 1;
                    healthy_probes += usize::from(pp.healthy(options));
                }
            }

            if let Some(cc) = conditioned {
                conditioned_probe.push((cc.scatter_pixels(), cc.error()));
                both_failed += usize::from(!cc.result.ok && plain.is_some_and(|p| !p.result.ok));
            }

            let (chosen, used_conditioned) = choose(plain, conditioned, options);
            let setting = conditioned.map_or(-1, |c| c.setting);
            conditioning_index[f] = match chosen {
                None => {
                    if block_conditioned_first {
                        block_setting
                    } else {
                        -1
                    }
                }
                Some(_) => {
                    if used_conditioned {
                        setting
                    } else {
                        -1
                    }
                }
            };
            let Some(solved) = chosen else {
                status[f] |= FrameStatus::FAILED; // motion stays (0, 0, 0)
                continue;
            };

            let result = solved.result;
            matches[f] = result.matches;
            residual_limit[f] = result.residual_limit_degrees;
            scatter[f] = result.raw_scatter_degrees;
            scatter_limit[f] = result.scatter_limit_degrees;
            inliers[f] = result.inliers;
            residual[f] = result.median_residual_degrees;
            agreement[f] = if result.mixed {
                result.agreement
            } else {
                f64::NAN
            };
            if result.mixed && result.agreement < options.mixed_motion_min_agreement {
                status[f] |= FrameStatus::MIXED_MOTION;
            }

            if !result.ok {
                status[f] |= FrameStatus::FAILED;
                continue;
            }

            decided += 1;
            if used_conditioned {
                chose_conditioned += 1;
                setting_used[setting as usize] = true;
            }

            m_pan[f] = result.pan;
            m_tilt[f] = result.tilt;
            m_roll[f] = result.roll;
            if result.pan.abs() > adapted.warning_degrees
                || result.tilt.abs() > adapted.warning_degrees
                || result.roll.abs() > adapted.warning_degrees
            {
                status[f] |= FrameStatus::LARGE_MOTION;
            }

            if result.at_limit {
                status[f] |= FrameStatus::SATURATED;
            }
        }

        // 3. Long-baseline matches for the drift anchors of the batch. The chained motion over the
        //    span is the plain sum of the frame-to-frame results, so each anchor is independent.
        if span > 0 {
            let first = span.max(begin.div_ceil(span) * span);
            let regular = if first < end {
                (end - 1 - first) / span + 1
            } else {
                0
            };
            let anchors = regular + usize::from(tail.is_some_and(|t| t >= begin && t < end));
            // The noise of the first frames calls for conditioning: have the setting ready for the anchors,
            // whose long-baseline matches need it before the frame-to-frame matches do.
            if automatic && begin == 0 && current < 0 {
                if let Some(first_measurement) = first_measurement.as_ref().filter(|m| m.active()) {
                    current = add_setting(
                        escalated(first_measurement.clone(), escalation),
                        options,
                        &mut settings,
                        &mut detectors,
                        &mut setting_used,
                    )?;
                    measured_at = 0;
                }
            }

            let anchor_setting = current;
            let anchor_frame = |a: usize| {
                if a < regular {
                    first + a * span
                } else {
                    tail.expect("the extra anchor is the tail")
                }
            };
            let outcomes = {
                let (store, detectors) = (&store, &detectors);
                let (m_pan, m_tilt, m_roll, conditioning_index) =
                    (&m_pan, &m_tilt, &m_roll, &conditioning_index);
                parallel::run(0, anchors, threads, cancellation, |a| {
                    let mut outcome = AnchorOutcome {
                        drift_reference: None,
                        made: None,
                        wanted: false,
                        solved: None,
                    };
                    let f = anchor_frame(a);
                    let mut g = f - span;
                    let to = store[f].as_ref().expect("kept");
                    if !context.in_buffer(to) {
                        return Ok(outcome);
                    }

                    // 4.5a step 1: if frame g is not in the buffer, the nearest buffered frame is taken.
                    while g < f && !context.in_buffer(store[g].as_ref().expect("kept")) {
                        g += 1;
                    }

                    if g >= f {
                        return Ok(outcome);
                    }

                    outcome.drift_reference = Some(g);
                    let from = store[g].as_ref().expect("kept");
                    let (mut cp, mut ct, mut cr) = (0.0f64, 0.0f64, 0.0f64);
                    for j in g + 1..=f {
                        cp += m_pan[j];
                        ct += m_tilt[j];
                        cr += m_roll[j];
                    }

                    // The picture kind that both frames have; in automatic mode a kind that only the earlier frame
                    // has is made for this frame from its held picture (kept to this solve) when the other kind does not do.
                    let try_plain = || -> Option<Solved> {
                        let p0 = from.plain.as_ref()?;
                        let p1 = match &to.plain {
                            Some(p1) => p1.clone(),
                            None => context.detect(picture!(f)?, plain_detector),
                        };
                        Some(context.solve_long(p0, &p1, to, cp, ct, cr))
                    };
                    let conditioned_id = if from.conditioned.is_some() {
                        from.conditioned_id
                    } else {
                        anchor_setting
                    };
                    let try_conditioned = |made: &mut Option<(KeySet, i32)>| -> Option<Solved> {
                        let id = conditioned_id;
                        if id < 0 {
                            return None;
                        }

                        let c0 = match from.conditioned_as(id) {
                            Some(c0) => c0.clone(),
                            None => context.detect(picture!(g)?, &detectors[id as usize]),
                        };
                        let c1 = match to.conditioned_as(id) {
                            Some(c1) => c1.clone(),
                            None => {
                                let c1 = context.detect(picture!(f)?, &detectors[id as usize]);
                                *made = Some((c1.clone(), id)); // kept for the anchor one span later (stored after this pass)
                                c1
                            }
                        };
                        Some(context.solve_long(&c0, &c1, to, cp, ct, cr))
                    };

                    let (mut plain, mut conditioned) = (None, None);
                    if conditioning_index[f] >= 0 {
                        conditioned = try_conditioned(&mut outcome.made);
                        if !Solved::is_ok(&conditioned) {
                            plain = try_plain();
                        }
                    } else {
                        plain = try_plain();
                        if !plain.is_some_and(|p: Solved| p.anchor_healthy(options)) {
                            conditioned = try_conditioned(&mut outcome.made);
                            outcome.wanted = true;
                        }
                    }

                    // An anchor is there to stop drift, so the tighter matches win: over a long baseline the
                    // matches of a noisy plain picture cannot tell a slowly moving object from the background.
                    let conditioned_wins = match conditioned {
                        Some(co) if co.result.ok => {
                            !Solved::is_ok(&plain)
                                || plain.is_some_and(|po| co.scatter_pixels() < po.scatter_pixels())
                        }
                        _ => false,
                    };
                    let use_conditioned = !plain.is_some_and(|pl| pl.anchor_healthy(options))
                        && (conditioned_wins || plain.is_none());
                    let Some(solved) = (if use_conditioned { conditioned } else { plain }) else {
                        return Ok(outcome);
                    };

                    outcome.solved = Some((
                        if use_conditioned { conditioned_id } else { -1 },
                        solved.result,
                    ));
                    Ok(outcome)
                })?
            };

            let mut any_wanted = false;
            for (a, outcome) in outcomes.into_iter().enumerate() {
                let f = anchor_frame(a);
                any_wanted |= outcome.wanted;
                if let Some(g) = outcome.drift_reference {
                    drift_reference[f] = g as i32;
                }

                if let Some((index, result)) = outcome.solved {
                    drift_conditioning_index[f] = index;
                    drift_matches[f] = result.matches;
                    drift_residual_limit[f] = result.residual_limit_degrees;
                    drift_scatter[f] = result.raw_scatter_degrees;
                    drift_scatter_limit[f] = result.scatter_limit_degrees;
                    drift_residual[f] = result.median_residual_degrees;
                    drift_agreement[f] = if result.mixed {
                        result.agreement
                    } else {
                        f64::NAN
                    };
                    if result.mixed && result.agreement < options.mixed_motion_min_agreement {
                        status[f] |= FrameStatus::MIXED_MOTION;
                    }

                    if result.ok {
                        long_ok[f] = true;
                        d_pan[f] = result.pan;
                        d_tilt[f] = result.tilt;
                        d_roll[f] = result.roll;
                    }
                }

                if let Some((key_set, id)) = outcome.made {
                    let keys = store[f].as_mut().expect("kept");
                    if keys.conditioned.is_none() {
                        keys.conditioned = Some(key_set);
                        keys.conditioned_id = id;
                    }
                }
            }

            if any_wanted {
                anchor_wanted_at = begin as i64;
            }
        }

        // 4. Automatic: which picture the next block makes first, and whether the noise has changed.
        if automatic {
            if !block_conditioned_first {
                conditioned_first = current >= 0 && chose_conditioned * 2 > decided;
            } else if (probes > 0 && healthy_probes == probes)
                || (decided > 0 && chose_conditioned * 2 < decided)
            {
                conditioned_first = false; // the plain picture is good again
                escalation = 1.0;
            }

            if conditioned_first && block_conditioned_first && probe_block && begin > 0 {
                let pictures: Vec<Option<StereoLumaFrame>> = held[..count]
                    .iter()
                    .flatten()
                    .take(1)
                    .cloned()
                    .map(Some)
                    .collect();
                let fresh = escalated(
                    measure_conditioning_with(&pictures, options, threads),
                    escalation,
                );
                measured_at = begin as i64;
                if fresh.active() && differs(&fresh, &settings[current as usize]) {
                    current = add_setting(
                        fresh,
                        options,
                        &mut settings,
                        &mut detectors,
                        &mut setting_used,
                    )?;
                }
            }

            // A drift anchor whose plain pictures did not do and that had no conditioned ones: prepare a setting,
            // so that the anchor frames of the coming blocks get the conditioned picture too.
            if current < 0
                && anchor_wanted_at == begin as i64
                && begin as i64 - measured_at >= interval
            {
                let fresh = match &first_measurement {
                    Some(first) if begin == 0 && first.noise.is_some() => first.clone(),
                    _ => {
                        let pictures: Vec<Option<StereoLumaFrame>> = held[..count]
                            .iter()
                            .flatten()
                            .take(noise_frames)
                            .cloned()
                            .map(Some)
                            .collect();
                        measure_conditioning_with(&pictures, options, threads)
                    }
                };
                measured_at = begin as i64;
                if fresh.active() {
                    current = add_setting(
                        escalated(fresh, escalation),
                        options,
                        &mut settings,
                        &mut detectors,
                        &mut setting_used,
                    )?;
                }
            }

            // Neither picture gave a solve for most pairs of the block: the setting may no longer fit the
            // light (a cut into the dark), so the noise is measured again on the next frames that need it.
            if both_failed * 2 > end - first_pair {
                measure_now = true;
            }

            held_previous = held[count - 1].take();
            held.iter_mut().for_each(|slot| *slot = None);
        }

        // Keep only what the next batch needs: the last frame and the frames a coming anchor refers to.
        let keep = span.max(1) as i64;
        let keep_from = end as i64 - keep;
        let mut j = (begin as i64 - keep).max(0);
        while j < keep_from {
            store[j as usize] = None;
            j += 1;
        }

        // Progress: one call per frame, in order (note 05, 4.1 step 5).
        for f in begin..end {
            check_cancelled()?;
            if let Some(progress) = progress.as_mut() {
                progress(AnalysisProgress {
                    frames_done: f as i32 + 1,
                    frame_count: n as i32,
                });
            }
        }

        check_cancelled()?;
        begin += batch;
    }

    // 5. Path: component-wise running sum, path[0] = 0, with the drift correction of note 05 4.5a.
    let (mut p_pan, mut p_tilt, mut p_roll) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    for f in 1..n {
        p_pan[f] = p_pan[f - 1] + m_pan[f];
        p_tilt[f] = p_tilt[f - 1] + m_tilt[f];
        p_roll[f] = p_roll[f - 1] + m_roll[f];
        let regular_anchor = span > 0 && f % span == 0 && f >= span;
        if !regular_anchor && Some(f) != tail {
            continue;
        }

        status[f] |= FrameStatus::DRIFT_ANCHOR;
        let mut g = f - span;
        let (direct_pan, direct_tilt, direct_roll);
        if long_ok[f] {
            g = drift_reference[f] as usize;
            (direct_pan, direct_tilt, direct_roll) = (d_pan[f], d_tilt[f], d_roll[f]);
        } else {
            status[f] |= FrameStatus::DRIFT_FAILED;
            if options.drift_failure == DriftFailureBehaviour::KeepPath {
                continue;
            }

            (direct_pan, direct_tilt, direct_roll) = (0.0, 0.0, 0.0);
        }

        // The anchor at the end of the clip reaches back over frames that are anchored already: its error
        // belongs to the frames after the last regular anchor.
        let spread_from = if regular_anchor {
            g
        } else {
            g.max(last_regular_anchor)
        };
        let count = f - spread_from;
        let e_pan = (p_pan[f] - p_pan[g] - direct_pan) / count as f64;
        let e_tilt = (p_tilt[f] - p_tilt[g] - direct_tilt) / count as f64;
        let e_roll = (p_roll[f] - p_roll[g] - direct_roll) / count as f64;
        for i in 1..=count {
            p_pan[spread_from + i] -= i as f64 * e_pan;
            p_tilt[spread_from + i] -= i as f64 * e_tilt;
            p_roll[spread_from + i] -= i as f64 * e_roll;
        }
    }

    // Summary of the conditioning.
    let conditioning = if !automatic {
        if current >= 0 {
            settings[current as usize].clone()
        } else {
            InputConditioning {
                mode: options.conditioning,
                ..InputConditioning::default()
            }
        }
    } else {
        let base = match setting_used.iter().position(|used| *used) {
            Some(used) => settings[used].clone(),
            None => InputConditioning {
                pedestal: 0.0,
                blur_sigma: 0.0,
                response_floor: 0.0,
                ..first_measurement
                    .clone()
                    .unwrap_or_else(|| InputConditioning {
                        mode: NoiseConditioning::Automatic,
                        ..InputConditioning::default()
                    })
            },
        };
        let tested = !conditioned_probe.is_empty()
            || !settings.is_empty()
            || first_measurement.as_ref().is_some_and(|m| m.active());
        let (plain_pixels, plain_error) = if tested {
            median(&mut plain_probe)
        } else {
            (f64::NAN, f64::NAN)
        };
        let (conditioned_pixels, conditioned_error) = median(&mut conditioned_probe);
        InputConditioning {
            probe_plain_scatter_pixels: plain_pixels,
            probe_plain_error_degrees: plain_error,
            probe_conditioned_scatter_pixels: conditioned_pixels,
            probe_conditioned_error_degrees: conditioned_error,
            ..base
        }
    };

    let elapsed = watch.elapsed();
    let trajectory = Trajectory::new(
        request.fps_numerator,
        request.fps_denominator,
        p_pan,
        p_tilt,
        p_roll,
        None,
        None,
        None,
        CorrectionStrength::None,
        Some(status),
    )?;
    Ok(AnalysisResult {
        path: trajectory,
        adapted,
        working_height,
        chained_motion_pan: m_pan,
        chained_motion_tilt: m_tilt,
        chained_motion_roll: m_roll,
        match_counts: matches,
        inlier_counts: inliers,
        median_residual_degrees: residual,
        drift_match_counts: drift_matches,
        drift_median_residual_degrees: drift_residual,
        drift_reference_frames: drift_reference,
        residual_limit_degrees: residual_limit,
        drift_residual_limit_degrees: drift_residual_limit,
        match_scatter_degrees: scatter,
        drift_match_scatter_degrees: drift_scatter,
        scatter_limit_degrees: scatter_limit,
        drift_scatter_limit_degrees: drift_scatter_limit,
        motion_agreement: agreement,
        drift_motion_agreement: drift_agreement,
        conditioning_index,
        drift_conditioning_index,
        conditioning_settings: settings,
        conditioning,
        elapsed,
        threads: threads_i32,
    })
}
