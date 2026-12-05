//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/AnalysisOptions.cs.

use crate::conditioning::NoiseConditioning;
use crate::conventions::StabilizerConventions;
use crate::dotnet::{format_r, min_f64};
use crate::error::{argument, out_of_range, StabilizerError};

/// One stage of the staged exhaustive rotation search (note 05, 4.5). Ranges in degrees (as given for
/// 29.97 fps, before the frame-rate clamp of 4.4a). A stage tries `centre + i * range / steps`,
/// i = -steps..steps, for every axis whose range is non-zero. `method` 0 = grid; any other value =
/// refinement stage (the reference's refinement algorithm is not established; this module uses its own).
/// The two thresholds are recorded from the reference configuration but NOT used by this module's score.
/// A NEGATIVE step count -n means `steps = round(n * range)`, with the range in degrees after the
/// frame-rate clamp (note 05, 4.4a; not used by the shipped configuration). A step count of 0 on an
/// axis with a non-zero range means that the axis is not searched by a grid stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchStage {
    pub pan_range: f64,
    pub tilt_range: f64,
    pub roll_range: f64,
    pub pan_steps: i32,
    pub tilt_steps: i32,
    pub roll_steps: i32,
    pub method: i32,
    pub param: i32,
    pub roll_opt_threshold: f64,
    pub ptr_opt_threshold: f64,
}

impl SearchStage {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        pan_range: f64,
        tilt_range: f64,
        roll_range: f64,
        pan_steps: i32,
        tilt_steps: i32,
        roll_steps: i32,
        method: i32,
        param: i32,
        roll_opt_threshold: f64,
        ptr_opt_threshold: f64,
    ) -> SearchStage {
        SearchStage {
            pan_range,
            tilt_range,
            roll_range,
            pan_steps,
            tilt_steps,
            roll_steps,
            method,
            param,
            roll_opt_threshold,
            ptr_opt_threshold,
        }
    }

    /// A grid stage (method 0, no parameter, thresholds 0): the C# constructor with its defaults.
    pub const fn grid(
        pan_range: f64,
        tilt_range: f64,
        roll_range: f64,
        pan_steps: i32,
        tilt_steps: i32,
        roll_steps: i32,
    ) -> SearchStage {
        SearchStage::new(
            pan_range, tilt_range, roll_range, pan_steps, tilt_steps, roll_steps, 0, 0, 0.0, 0.0,
        )
    }
}

/// Tone curve applied to the linear luma before keypoint detection (this module's choice).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LumaTransfer {
    /// Square root: roughly equalises photon noise and lifts shadows. Default.
    #[default]
    SquareRoot = 0,

    /// Detect on the linear values as they are.
    Linear = 1,
}

/// What to do when the long-baseline drift match of note 05 4.5a fails (OPEN in the note).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DriftFailureBehaviour {
    /// Leave the chained path as it is. Default.
    #[default]
    KeepPath = 0,

    /// Treat the directly measured rotation over the span as zero (the other branch seen in the note).
    AssumeNoMotion = 1,
}

/// Which frame the drift step of note 05 4.5a matches against when frame g = f - span cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DriftReferenceRule {
    /// Literal reading, default: only a frame the provider did not deliver is "not in the buffer";
    /// then the nearest delivered frame between g and f is taken.
    #[default]
    BufferedFrames = 0,

    /// A frame without any keypoint in both eyes (black, blank) also counts as not buffered.
    UsableFrames = 1,
}

/// Every tunable of the analysis. Defaults are the values of the reference's image-only
/// configuration for a 180-degree dual fisheye (note 05, sections 2.3, 4.4, 4.4a, 4.5, 4.5a) where the
/// note gives one; members marked "own" belong to this module's own detector / matcher / score.
/// The member documentation is in the C# source and in the module README, section 2 "Parameters".
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisOptions {
    // ---- frame preparation (note 05, 4.2) ----
    /// base_height: the frame is shrunk by floor(height / base_height). 2160.
    pub base_height: i32,

    // ---- conditioning for dark, noisy footage (own) ----
    /// own: how pedestal and pre-blur are chosen.
    pub conditioning: NoiseConditioning,
    /// own: number of frames whose pictures one noise measurement uses (1 to 4; both eyes of each).
    pub noise_estimation_frames: i32,
    /// own: while conditioning, the plain picture and the noise are tried again every this many frames (multiple of 16).
    pub plain_probe_interval_frames: i32,
    /// own: a new noise measurement replaces the setting in use only when the blur differs by more than this
    /// factor or the pedestal by more than its square.
    pub conditioning_change_ratio: f64,
    /// own: noise standard deviation, detector units behind the fixed 5 x 5 blur, that the automatic pre-blur aims at.
    pub target_noise_level: f64,
    /// own: scatter (working pixels) up to which a frame pair keeps its plain picture.
    pub probe_healthy_scatter_pixels: f64,
    /// own: scatter (working pixels) up to which a drift anchor keeps its plain picture.
    pub anchor_healthy_scatter_pixels: f64,
    /// own: limit of the automatic pedestal in dark-noise sigmas.
    pub max_pedestal_sigmas: f64,
    /// own: keypoints per eye a conditioned picture should yield; 0 = fixed threshold only.
    pub conditioned_keypoint_target: i32,
    /// own: limit of admitted weak corners per grid cell; 0 = no limit beyond `keypoints_per_cell`.
    pub conditioned_keypoints_per_cell: i32,
    /// own: floor of the adaptive threshold as a multiple of the largest corner response of simulated noise.
    pub noise_floor_factor: f64,
    /// own: limits of the automatic pre-blur sigma, working pixels.
    pub min_blur_sigma: f64,
    pub max_blur_sigma: f64,
    /// own: up to this sigma the pre-blur is doubled (at most twice) when neither picture solves most pairs of a block.
    pub max_escalated_blur_sigma: f64,
    /// own: pedestal for `NoiseConditioning::Fixed`, units of the delivered luma.
    pub fixed_pedestal: f64,
    /// own: Gaussian pre-blur sigma for `NoiseConditioning::Fixed`, working pixels; 0 = none.
    pub fixed_blur_sigma: f64,

    // ---- keypoints (note 05, 4.4) ----
    /// own: tone curve before detection.
    pub transfer: LumaTransfer,
    /// RENO.patchSize: descriptor patch side in working pixels. 25.
    pub patch_size: i32,
    /// own: minimum corner response (the picture is first scaled to mean 64).
    pub response_threshold: f64,
    /// own: Harris constant.
    pub harris_k: f64,
    /// grid.horz_cell_count. 45. Applied per eye.
    pub grid_columns: i32,
    /// grid.vert_cell_count. 18.
    pub grid_rows: i32,
    /// grid.num_kps_in_cell. 8.
    pub keypoints_per_cell: i32,
    /// |grid.horz_margin|, working pixels kept free at the left and right border.
    pub horizontal_margin: i32,
    /// |grid.top_margin|.
    pub top_margin: i32,
    /// |grid.bottom_margin|.
    pub bottom_margin: i32,

    // ---- matching (note 05, 4.4) ----
    /// matching.max_vecor_ratio_h: a match may move at most this fraction of the eye-image width. 0.05.
    pub max_vector_ratio_h: f64,
    /// matching.max_vecor_ratio_v. 0.05.
    pub max_vector_ratio_v: f64,
    /// own: the search radius is additionally limited to this factor times the displacement that the largest
    /// searched rotation can cause.
    pub match_radius_factor: f64,
    /// matching.dist_ratio_shift. 4: accept when best * 2^shift <= second * (2^shift - offset) (own reading).
    pub dist_ratio_shift: i32,
    /// matching.dist_ratio_offset. 3.
    pub dist_ratio_offset: i32,
    /// max_dist: largest accepted descriptor (Hamming) distance. 70.
    pub max_descriptor_distance: i32,
    /// own: for the long-baseline drift match, look for each keypoint where the chained motion predicts it.
    pub predict_long_match: bool,

    // ---- rotation solve (note 05, 4.4 / 4.5) ----
    /// max_feat_num. 2800 matches at most enter the solve (both eyes together).
    pub max_features: i32,
    /// det_angle: only points within this full field angle are used. 180.
    pub detection_angle_degrees: f64,
    /// max_det_pan / tilt / roll, degrees at 29.97 fps. 4 / 4 / 3.
    pub max_det_pan: f64,
    pub max_det_tilt: f64,
    pub max_det_roll: f64,
    /// max_det_*_lp for the long-baseline match. 5 / 5 / 5.
    pub max_det_pan_long: f64,
    pub max_det_tilt_long: f64,
    pub max_det_roll_long: f64,
    /// warning_*: a larger per-frame motion sets the LargeMotion status. 1.5 degrees at 29.97 fps.
    pub warning_degrees: f64,
    /// opt: the frame-to-frame stage list.
    pub stages: Vec<SearchStage>,
    /// opt_long: the stage list of the drift match.
    pub long_stages: Vec<SearchStage>,
    /// own: fewer matches (or fewer inliers of the final fit) than this = the solve fails.
    pub min_matches: i32,
    /// own: the refinement stage halves its step until it is below this many degrees.
    pub refine_min_step_degrees: f64,
    /// own: finish the refinement stage with a least-squares fit on the inliers.
    pub least_squares_polish: bool,
    /// own: inliers of the polish are matches within this factor times the median residual ...
    pub polish_inlier_factor: f64,
    /// own: ... but never tighter than this many WORKING pixels (as an angle at the image centre).
    pub polish_inlier_floor_pixels: f64,
    /// own: radius gate. `f64::INFINITY` switches the gate off.
    pub max_residual_to_radius_ratio: f64,
    /// own: scatter gate, working pixels. `f64::INFINITY` switches it off.
    pub max_scatter_pixels: f64,
    /// own: error gate, degrees. `f64::INFINITY` switches it off.
    pub max_motion_error_degrees: f64,
    /// own: widening of `max_scatter_pixels` per degree of solved rotation.
    pub scatter_allowance_per_degree: f64,
    /// own: mixed-motion test: median residual above this many times the scatter. `f64::INFINITY` = test off.
    pub mixed_motion_ratio: f64,
    /// own: second sign of mixed motion: more than this fraction of the matches outside the agreement band.
    pub mixed_motion_outlier_fraction: f64,
    /// own: a match agrees with a rotation when it lies within this many times the scatter.
    pub mixed_motion_band_factor: f64,
    /// own: the area-majority rotation replaces the median solve only when its agreement is higher by this much.
    pub mixed_motion_min_gain: f64,
    /// own: below this agreement a tripped solve sets `FrameStatus::MIXED_MOTION`.
    pub mixed_motion_min_agreement: f64,
    /// OPEN: a refinement stage keeps every angle within +/- its range of the estimate it started from.
    pub confine_refinement_to_stage_range: bool,
    /// own: an eye image with more than this fraction of non-finite samples is not analysed.
    pub max_invalid_pixel_fraction: f64,

    // ---- path (note 05, 4.4a / 4.5a) ----
    /// adjusting_params_to_fps. true.
    pub adjust_parameters_to_fps: bool,
    /// period. 301 (only reported in the adapted parameters).
    pub period: i32,
    /// drift_offset_span: re-anchor the path every N frames at 29.97 fps. 5. 0 switches the drift correction off.
    pub drift_offset_span: i32,
    /// drift_offset_span_min. 3.
    pub drift_offset_span_min: i32,
    /// OPEN (note 05, 4.5a): behaviour when the long match or its solve fails.
    pub drift_failure: DriftFailureBehaviour,
    /// OPEN (note 05, 4.5a step 1): which frames count as "in the buffer" for the drift step.
    pub drift_reference: DriftReferenceRule,
    /// own: also anchors the LAST frame of the clip when it is not a multiple of the span.
    pub anchor_clip_end: bool,

    // ---- driver ----
    /// Refuse clips that fail the length rule of note 05 section 3 (more than 10 * ceil(fps) frames).
    pub enforce_minimum_length: bool,
    /// Upper bound on worker threads. The result does not depend on it.
    pub max_threads: i32,
    /// All sign conventions.
    pub conventions: StabilizerConventions,
}

impl Default for AnalysisOptions {
    fn default() -> Self {
        AnalysisOptions {
            base_height: 2160,
            conditioning: NoiseConditioning::Automatic,
            noise_estimation_frames: 4,
            plain_probe_interval_frames: 64,
            conditioning_change_ratio: 1.25,
            target_noise_level: 0.4,
            probe_healthy_scatter_pixels: 2.0,
            anchor_healthy_scatter_pixels: 1.0,
            max_pedestal_sigmas: 3.3,
            conditioned_keypoint_target: 150,
            conditioned_keypoints_per_cell: 0,
            noise_floor_factor: 1.0,
            min_blur_sigma: 0.5,
            max_blur_sigma: 8.0,
            max_escalated_blur_sigma: 24.0,
            fixed_pedestal: 0.0,
            fixed_blur_sigma: 0.0,
            transfer: LumaTransfer::SquareRoot,
            patch_size: 25,
            response_threshold: 1000.0,
            harris_k: 0.04,
            grid_columns: 45,
            grid_rows: 18,
            keypoints_per_cell: 8,
            horizontal_margin: 20,
            top_margin: 25,
            bottom_margin: 20,
            max_vector_ratio_h: 0.05,
            max_vector_ratio_v: 0.05,
            match_radius_factor: 1.0,
            dist_ratio_shift: 4,
            dist_ratio_offset: 3,
            max_descriptor_distance: 70,
            predict_long_match: true,
            max_features: 2800,
            detection_angle_degrees: 180.0,
            max_det_pan: 4.0,
            max_det_tilt: 4.0,
            max_det_roll: 3.0,
            max_det_pan_long: 5.0,
            max_det_tilt_long: 5.0,
            max_det_roll_long: 5.0,
            warning_degrees: 1.5,
            stages: vec![
                SearchStage::new(0.0, 4.0, 0.0, 0, 7, 0, 0, 0, 0.0, 0.2),
                SearchStage::new(4.0, 0.0, 0.0, 7, 0, 0, 0, 0, 0.0, 0.2),
                SearchStage::new(0.0, 0.0, 3.0, 0, 0, 7, 0, 0, 0.4, 0.4),
                SearchStage::new(1.0, 1.0, 0.7, 1, 1, 1, 7, 100, 0.4, 0.4),
            ],
            long_stages: vec![SearchStage::new(1.0, 1.0, 1.0, 1, 1, 1, 1, 100, 0.0, 0.0)],
            min_matches: 12,
            refine_min_step_degrees: 0.002,
            least_squares_polish: true,
            polish_inlier_factor: 3.0,
            polish_inlier_floor_pixels: 1.0,
            max_residual_to_radius_ratio: 0.3,
            max_scatter_pixels: 3.0,
            max_motion_error_degrees: 0.05,
            scatter_allowance_per_degree: 0.03,
            mixed_motion_ratio: 1.5,
            mixed_motion_outlier_fraction: 0.25,
            mixed_motion_band_factor: 2.5,
            mixed_motion_min_gain: 0.1,
            mixed_motion_min_agreement: 0.5,
            confine_refinement_to_stage_range: true,
            max_invalid_pixel_fraction: 0.05,
            adjust_parameters_to_fps: true,
            period: 301,
            drift_offset_span: 5,
            drift_offset_span_min: 3,
            drift_failure: DriftFailureBehaviour::KeepPath,
            drift_reference: DriftReferenceRule::BufferedFrames,
            anchor_clip_end: true,
            enforce_minimum_length: true,
            max_threads: 8,
            conventions: StabilizerConventions::DEFAULT,
        }
    }
}

fn range_error<T>(
    name: &str,
    value: impl std::fmt::Display,
    message: &str,
) -> Result<T, StabilizerError> {
    out_of_range(format!(
        "{message} (Parameter '{name}')\nActual value was {value}."
    ))
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn positive(value: f64, name: &str) -> Result<(), StabilizerError> {
    if !(value > 0.0) || value.is_infinite() {
        return range_error(
            name,
            format_r(value),
            &format!("{name} must be positive and finite."),
        );
    }

    Ok(())
}

fn check_stages(stages: &[SearchStage], name: &str, required: bool) -> Result<(), StabilizerError> {
    if required && stages.is_empty() {
        return argument(format!(
            "{name} must contain at least one search stage. (Parameter '{name}')"
        ));
    }

    for stage in stages {
        for range in [stage.pan_range, stage.tilt_range, stage.roll_range] {
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(range >= 0.0) || range.is_infinite() {
                return range_error(
                    name,
                    format_r(range),
                    &format!("{name}: a stage range must be finite and not negative."),
                );
            }
        }
    }

    Ok(())
}

impl AnalysisOptions {
    /// Factor of the error estimate of `max_motion_error_degrees` (measured on nine synthetic scenes: 1.5 to 2.4).
    pub const MOTION_ERROR_FACTOR: f64 = 1.7;

    /// Fails with an argument error when a value cannot be used. (The C# checks for null stage lists and for
    /// undefined enumeration values have no counterpart: neither can be expressed here.)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn validate(&self) -> Result<(), StabilizerError> {
        self.conventions.validate()?;
        if self.base_height <= 0 {
            return range_error(
                "BaseHeight",
                self.base_height,
                "BaseHeight must be positive.",
            );
        }

        if self.patch_size < 5 || self.patch_size > 63 || (self.patch_size & 1) == 0 {
            return argument("PatchSize must be odd, between 5 and 63. (Parameter 'PatchSize')");
        }

        if self.grid_columns <= 0 || self.grid_rows <= 0 || self.keypoints_per_cell <= 0 {
            return argument(
                "The keypoint grid must have positive dimensions. (Parameter 'GridColumns')",
            );
        }

        if self.horizontal_margin < 0 || self.top_margin < 0 || self.bottom_margin < 0 {
            return out_of_range(
                "The grid margins cannot be negative. (Parameter 'HorizontalMargin')",
            );
        }

        if self.max_features <= 0 {
            return range_error(
                "MaxFeatures",
                self.max_features,
                "MaxFeatures must be positive.",
            );
        }

        if self.min_matches < 3 {
            return range_error(
                "MinMatches",
                self.min_matches,
                "MinMatches must be at least 3.",
            );
        }

        if self.dist_ratio_shift < 0
            || self.dist_ratio_shift > 16
            || self.dist_ratio_offset < 0
            || self.dist_ratio_offset > 1 << self.dist_ratio_shift
        {
            return out_of_range("DistRatioShift must be 0..16 and DistRatioOffset 0..2^shift. (Parameter 'DistRatioShift')");
        }

        if self.max_descriptor_distance < 0 {
            return range_error(
                "MaxDescriptorDistance",
                self.max_descriptor_distance,
                "MaxDescriptorDistance cannot be negative.",
            );
        }

        positive(self.response_threshold, "ResponseThreshold")?;
        positive(self.max_vector_ratio_h, "MaxVectorRatioH")?;
        positive(self.max_vector_ratio_v, "MaxVectorRatioV")?;
        positive(self.match_radius_factor, "MatchRadiusFactor")?;
        positive(self.detection_angle_degrees, "DetectionAngleDegrees")?;
        positive(self.max_det_pan, "MaxDetPan")?;
        positive(self.max_det_tilt, "MaxDetTilt")?;
        positive(self.max_det_roll, "MaxDetRoll")?;
        positive(self.max_det_pan_long, "MaxDetPanLong")?;
        positive(self.max_det_tilt_long, "MaxDetTiltLong")?;
        positive(self.max_det_roll_long, "MaxDetRollLong")?;
        positive(self.warning_degrees, "WarningDegrees")?;
        positive(self.refine_min_step_degrees, "RefineMinStepDegrees")?;
        positive(self.polish_inlier_factor, "PolishInlierFactor")?;
        positive(self.polish_inlier_floor_pixels, "PolishInlierFloorPixels")?;
        if !(self.max_residual_to_radius_ratio > 0.0) {
            return range_error(
                "MaxResidualToRadiusRatio",
                format_r(self.max_residual_to_radius_ratio),
                "MaxResidualToRadiusRatio must be positive (PositiveInfinity = no gate).",
            );
        }

        if !(self.max_scatter_pixels > 0.0) {
            return range_error(
                "MaxScatterPixels",
                format_r(self.max_scatter_pixels),
                "MaxScatterPixels must be positive (PositiveInfinity = no gate).",
            );
        }

        if !(self.max_motion_error_degrees > 0.0) {
            return range_error(
                "MaxMotionErrorDegrees",
                format_r(self.max_motion_error_degrees),
                "MaxMotionErrorDegrees must be positive (PositiveInfinity = no gate).",
            );
        }

        if !(self.scatter_allowance_per_degree >= 0.0)
            || self.scatter_allowance_per_degree.is_infinite()
        {
            return range_error(
                "ScatterAllowancePerDegree",
                format_r(self.scatter_allowance_per_degree),
                "ScatterAllowancePerDegree must be finite and not negative.",
            );
        }

        if !(self.mixed_motion_ratio > 0.0) {
            return range_error(
                "MixedMotionRatio",
                format_r(self.mixed_motion_ratio),
                "MixedMotionRatio must be positive (PositiveInfinity = no test).",
            );
        }

        positive(self.mixed_motion_band_factor, "MixedMotionBandFactor")?;
        if !(self.mixed_motion_outlier_fraction > 0.0 && self.mixed_motion_outlier_fraction <= 1.0)
        {
            return range_error(
                "MixedMotionOutlierFraction",
                format_r(self.mixed_motion_outlier_fraction),
                "MixedMotionOutlierFraction must be in (0, 1].",
            );
        }

        if !(self.mixed_motion_min_gain >= 0.0 && self.mixed_motion_min_gain <= 1.0)
            || !(self.mixed_motion_min_agreement >= 0.0 && self.mixed_motion_min_agreement <= 1.0)
        {
            return out_of_range("MixedMotionMinGain and MixedMotionMinAgreement must be between 0 and 1. (Parameter 'MixedMotionMinGain')");
        }

        if self.plain_probe_interval_frames < 16 || self.plain_probe_interval_frames % 16 != 0 {
            return range_error(
                "PlainProbeIntervalFrames",
                self.plain_probe_interval_frames,
                "PlainProbeIntervalFrames must be a positive multiple of 16.",
            );
        }

        if !(self.conditioning_change_ratio > 1.0) || self.conditioning_change_ratio.is_infinite() {
            return range_error(
                "ConditioningChangeRatio",
                format_r(self.conditioning_change_ratio),
                "ConditioningChangeRatio must be finite and above 1.",
            );
        }

        if self.noise_estimation_frames < 1 || self.noise_estimation_frames > 4 {
            return range_error(
                "NoiseEstimationFrames",
                self.noise_estimation_frames,
                "NoiseEstimationFrames must be 1 to 4.",
            );
        }

        positive(self.target_noise_level, "TargetNoiseLevel")?;
        positive(self.max_pedestal_sigmas, "MaxPedestalSigmas")?;
        positive(self.noise_floor_factor, "NoiseFloorFactor")?;
        if self.conditioned_keypoints_per_cell < 0 {
            return range_error(
                "ConditionedKeypointsPerCell",
                self.conditioned_keypoints_per_cell,
                "ConditionedKeypointsPerCell cannot be negative.",
            );
        }

        if self.conditioned_keypoint_target < 0 {
            return range_error(
                "ConditionedKeypointTarget",
                self.conditioned_keypoint_target,
                "ConditionedKeypointTarget cannot be negative.",
            );
        }

        if !(self.anchor_healthy_scatter_pixels >= 0.0) {
            return range_error(
                "AnchorHealthyScatterPixels",
                format_r(self.anchor_healthy_scatter_pixels),
                "AnchorHealthyScatterPixels cannot be negative.",
            );
        }

        if !(self.probe_healthy_scatter_pixels >= 0.0) {
            return range_error(
                "ProbeHealthyScatterPixels",
                format_r(self.probe_healthy_scatter_pixels),
                "ProbeHealthyScatterPixels cannot be negative.",
            );
        }

        if !(self.min_blur_sigma >= 0.0)
            || !(self.max_blur_sigma >= self.min_blur_sigma)
            || self.max_blur_sigma > 32.0
        {
            return range_error(
                "MaxBlurSigma",
                format_r(self.max_blur_sigma),
                "The blur limits must satisfy 0 <= MinBlurSigma <= MaxBlurSigma <= 32.",
            );
        }

        if !(self.max_escalated_blur_sigma >= 0.0) || self.max_escalated_blur_sigma > 32.0 {
            return range_error(
                "MaxEscalatedBlurSigma",
                format_r(self.max_escalated_blur_sigma),
                "MaxEscalatedBlurSigma must be between 0 and 32.",
            );
        }

        if !self.fixed_pedestal.is_finite() {
            return range_error(
                "FixedPedestal",
                format_r(self.fixed_pedestal),
                "FixedPedestal must be finite.",
            );
        }

        if !(self.fixed_blur_sigma >= 0.0) || self.fixed_blur_sigma > 32.0 {
            return range_error(
                "FixedBlurSigma",
                format_r(self.fixed_blur_sigma),
                "FixedBlurSigma must be between 0 and 32.",
            );
        }

        if !(self.max_invalid_pixel_fraction >= 0.0 && self.max_invalid_pixel_fraction <= 1.0) {
            return range_error(
                "MaxInvalidPixelFraction",
                format_r(self.max_invalid_pixel_fraction),
                "MaxInvalidPixelFraction must be between 0 and 1.",
            );
        }

        if !(self.harris_k >= 0.0 && self.harris_k < 0.25) {
            return range_error(
                "HarrisK",
                format_r(self.harris_k),
                "HarrisK must be in [0, 0.25).",
            );
        }

        if self.period <= 0 {
            return range_error("Period", self.period, "Period must be positive.");
        }

        check_stages(&self.stages, "Stages", true)?;
        check_stages(&self.long_stages, "LongStages", self.drift_offset_span > 0)
    }
}

/// The parameters after the frame-rate adaptation of note 05 section 4.4a.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptedParameters {
    /// r = round(fps) / 29.97.
    pub ratio: f64,
    /// min(1, 1 / r).
    pub scale: f64,
    /// round((period div 2) * 2 * r) + 1: 301 at 29.97, 602 at 59.94.
    pub period: i32,
    /// max(round(drift_offset_span * r), drift_offset_span_min): 5 at 29.97, 10 at 59.94. 0 = off.
    pub drift_span: i32,
    pub max_det_pan: f64,
    pub max_det_tilt: f64,
    pub max_det_roll: f64,
    pub max_det_pan_long: f64,
    pub max_det_tilt_long: f64,
    pub max_det_roll_long: f64,
    pub warning_degrees: f64,
    pub stages: Vec<SearchStage>,
    pub long_stages: Vec<SearchStage>,
}

impl AdaptedParameters {
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn compute(
        options: &AnalysisOptions,
        fps: f64,
    ) -> Result<AdaptedParameters, StabilizerError> {
        if !(fps > 0.0) {
            return out_of_range(
                "Specified argument was out of the range of valid values. (Parameter 'fps')",
            );
        }

        let r = if options.adjust_parameters_to_fps {
            Self::round(fps) / 29.97
        } else {
            1.0
        };
        let scale = min_f64(1.0, 1.0 / r);
        let period = if options.adjust_parameters_to_fps {
            Self::round((options.period / 2 * 2) as f64 * r) as i32 + 1
        } else {
            options.period
        };
        let span = if options.drift_offset_span <= 0 {
            0
        } else if options.adjust_parameters_to_fps {
            (Self::round(options.drift_offset_span as f64 * r) as i32)
                .max(options.drift_offset_span_min)
        } else {
            options.drift_offset_span
        };

        let (pan, tilt, roll) = (
            options.max_det_pan * scale,
            options.max_det_tilt * scale,
            options.max_det_roll * scale,
        );
        let (pan_l, tilt_l, roll_l) = (
            options.max_det_pan_long * scale,
            options.max_det_tilt_long * scale,
            options.max_det_roll_long * scale,
        );

        // 4.4a: range = min(range, scaled max_det); a negative step count -n means steps = round(n * range).
        fn steps(steps: i32, range: f64) -> i32 {
            if steps >= 0 {
                steps
            } else {
                AdaptedParameters::round(-(steps as f64) * range) as i32
            }
        }

        fn clamp(stages: &[SearchStage], p: f64, t: f64, rl: f64) -> Vec<SearchStage> {
            stages
                .iter()
                .map(|s| {
                    let (pan, tilt, roll) = (
                        min_f64(s.pan_range, p),
                        min_f64(s.tilt_range, t),
                        min_f64(s.roll_range, rl),
                    );
                    SearchStage {
                        pan_range: pan,
                        tilt_range: tilt,
                        roll_range: roll,
                        pan_steps: steps(s.pan_steps, pan),
                        tilt_steps: steps(s.tilt_steps, tilt),
                        roll_steps: steps(s.roll_steps, roll),
                        ..*s
                    }
                })
                .collect()
        }

        Ok(AdaptedParameters {
            ratio: r,
            scale,
            period,
            drift_span: span,
            max_det_pan: pan,
            max_det_tilt: tilt,
            max_det_roll: roll,
            max_det_pan_long: pan_l,
            max_det_tilt_long: tilt_l,
            max_det_roll_long: roll_l,
            warning_degrees: options.warning_degrees * scale,
            stages: clamp(&options.stages, pan, tilt, roll),
            long_stages: clamp(&options.long_stages, pan_l, tilt_l, roll_l),
        })
    }

    /// `Math.Round(value, MidpointRounding.AwayFromZero)`.
    pub(crate) fn round(value: f64) -> f64 {
        value.round()
    }
}

/// The clip-length rule of note 05 section 3 / note 06 section 2.3.
pub mod eligibility {
    use crate::error::{out_of_range, StabilizerError};

    /// F = ceil(num / den'), den' = 1000 when den = 1001.
    pub fn ceiling_fps(fps_numerator: i32, fps_denominator: i32) -> Result<i32, StabilizerError> {
        if fps_numerator <= 0 || fps_denominator <= 0 {
            return out_of_range("Specified argument was out of the range of valid values. (Parameter 'fpsNumerator')");
        }

        let den: i64 = if fps_denominator == 1001 {
            1000
        } else {
            fps_denominator as i64
        };
        Ok(((fps_numerator as i64 + den - 1) / den) as i32)
    }

    /// Smallest frame count that is accepted: 10 * F + 1 (601 at 59.94, 301 at 29.97).
    pub fn minimum_frame_count(
        fps_numerator: i32,
        fps_denominator: i32,
    ) -> Result<i32, StabilizerError> {
        Ok(10 * ceiling_fps(fps_numerator, fps_denominator)? + 1)
    }

    /// True when 10 * F < frame_count (strictly): the clip must be longer than 10 seconds.
    pub fn is_long_enough(
        frame_count: i64,
        fps_numerator: i32,
        fps_denominator: i32,
    ) -> Result<bool, StabilizerError> {
        Ok(10i64 * (ceiling_fps(fps_numerator, fps_denominator)? as i64) < frame_count)
    }
}
