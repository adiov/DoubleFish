//! Not a port of a C# test file: the image chain of the stabilization compared with the C# engine,
//! value by value.
//!
//! Both sides build the same synthetic clip from integer arithmetic (block noise in both halves of
//! an 8192 x 4320 frame, shifted a little from frame to frame, with patches of low contrast and
//! patches without texture) and the same RF 5.2mm lens model with per-unit values, and run
//! `StabilizationFeatures.Extract`, `ImageStabilizationGeometry` (`Project`, `Triangulate`,
//! `MatchFrames`), `StabilizationMatcher`, `StabilizationRanking`, `ImageMotionFit`
//! (`FindShortCenter`, `RefineShort`, `RefineLong`, `FitHybrid`, with every evaluated candidate),
//! `StabilizationAnalysis.AddFrame` and `HybridOpticalAnalysis.AddFrame` over
//! `HybridGyroTrajectory`. The C# side (`Chain.cs` of the oracle project, see
//! `stabilization_oracle`) wrote every value as a 64-bit word; this test computes the same values
//! in the same order and compares the bits.

use rayon::prelude::*;

use super::stabilization_oracle::{self, hash, Comparison};
use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel, Rational};
use crate::calibration::factory_lens_defaults;
use crate::corrections::hybrid_gyro_trajectory::HybridGyroTrajectory;
use crate::corrections::hybrid_optical_analysis::HybridOpticalAnalysis;
use crate::corrections::image_motion_fit::{
    find_short_center, fit_hybrid, frame_rate_ratio, refine_long, refine_short, Angles, ObjectiveSample,
};
use crate::corrections::image_stabilization_geometry::{
    create_inverse_radius, displacement_limit, ImageStabilizationGeometry, MotionInput, Ray, StereoPointPair, TrackingFrame,
};
use crate::corrections::numerics::Vector3;
use crate::corrections::stabilization_analysis::{Stage, StabilizationAnalysis};
use crate::corrections::stabilization_features::{self, Eye};
use crate::corrections::{stabilization_matcher, stabilization_ranking};
use crate::CancellationToken;

const WIDTH: i32 = 8192;
const HEIGHT: i32 = 4320;

/// Two octaves of block noise: the same texture in both halves, the right one shifted by a disparity.
pub(super) fn generate(frame: i32, disparity: i32) -> Vec<f32> {
    let mut luma = vec![0.0_f32; (WIDTH * HEIGHT) as usize];
    let shift_x = 6 * frame + frame * frame % 3;
    let shift_y = 2 * frame;
    luma.par_chunks_mut(WIDTH as usize).enumerate().for_each(|(y, row)| {
        let v = (y as i32 + 100000 + shift_y) as u32;
        for (x, value) in row.iter_mut().enumerate() {
            let x = x as i32;
            let right = x >= WIDTH / 2;
            let u = ((if right { x - WIDTH / 2 + disparity } else { x }) + 100000 + shift_x) as u32;
            let code = 3 * (hash(u / 10, v / 10) & 255) as i32 + (hash(u / 4 + 7777, v / 4) & 255) as i32;
            // Patches without texture and patches of low contrast leave some grid cells short of points.
            let level = (hash(u / 300 + 99, v / 300) & 3) as i32;
            *value = (code * level) as f32 / 3060.0_f32;
        }
    });
    luma
}

pub(super) fn model() -> FactoryLensModel {
    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), WIDTH, HEIGHT, None, None).unwrap();
    let path = stabilization_oracle::data_file("stabilization model", "lens-shifts.json")
        .expect("supply the lens calibration used to generate the stabilization references");
    let [left, right]: [(i32, i32); 2] =
        serde_json::from_slice(&std::fs::read(path).expect("read lens shifts")).expect("two pairs of lens shifts in nanometres");
    // Per-unit values of the size found in a clip, so that every term of the ray model is exercised.
    FactoryLensModel {
        left_eye: FactoryEyeModel {
            center_x_pixels: model.left_eye.center_x_pixels + 18.5,
            center_y_pixels: model.left_eye.center_y_pixels - 18.25,
            magnify_horizontal: 1.0007,
            magnify_vertical: 0.9995,
            yaw_degrees: -0.012,
            pitch_degrees: 0.104,
            roll_degrees: -0.093,
            ..model.left_eye
        },
        right_eye: FactoryEyeModel {
            center_x_pixels: model.right_eye.center_x_pixels - 11.75,
            center_y_pixels: model.right_eye.center_y_pixels + 25.75,
            magnify_horizontal: 0.9991,
            magnify_vertical: 1.0004,
            yaw_degrees: 0.079,
            pitch_degrees: -0.052,
            roll_degrees: 0.082,
            ..model.right_eye
        },
        left_calibration_shift_nanometres: left,
        right_calibration_shift_nanometres: right,
        source: CalibrationSource::ClipMetadata,
        ..model
    }
}

pub(super) fn gyro(frame: i32) -> Vector3 {
    let part = |salt: u32| (hash(frame as u32, salt) & 255) as f32;
    Vector3::new(
        0.05_f32 * frame as f32 + part(1) / 4096.0_f32,
        -0.02_f32 * frame as f32 + part(2) / 8192.0_f32,
        0.01_f32 * frame as f32 - part(3) / 8192.0_f32,
    )
}

/// The values of the image chain in the reference.
trait ChainValues {
    fn sample(&mut self, actual: ObjectiveSample, what: &str);
    fn ray(&mut self, actual: Ray, what: &str);
    fn eye(&mut self, eye: &Eye, what: &str);
    fn pairs(&mut self, pairs: &[StereoPointPair], what: &str);
    fn matches(&mut self, input: &MotionInput, what: &str);
}

impl ChainValues for Comparison {
    fn sample(&mut self, actual: ObjectiveSample, what: &str) {
        self.number(actual.cost, what);
        self.number(actual.planar_rank_residual, what);
        self.number(actual.azimuth_rank_residual, what);
    }

    fn ray(&mut self, actual: Ray, what: &str) {
        self.number(actual.x, what);
        self.number(actual.y, what);
        self.number(actual.z, what);
    }

    fn eye(&mut self, eye: &Eye, what: &str) {
        self.integer(i64::from(eye.width), what);
        self.integer(i64::from(eye.height), what);
        self.integer(eye.features.len() as i64, what);
        for feature in eye.features.iter() {
            self.integer(i64::from(feature.x), what);
            self.integer(i64::from(feature.y), what);
            self.integer(i64::from(feature.response), what);
            self.integer(i64::from(feature.cell), what);
            self.integer(feature.descriptor as u64 as i64, what);
            self.integer((feature.descriptor >> 64) as u64 as i64, what);
        }
    }

    fn pairs(&mut self, pairs: &[StereoPointPair], what: &str) {
        self.integer(pairs.len() as i64, what);
        for pair in pairs {
            self.ray(pair.reference, what);
            self.ray(pair.current, what);
        }
    }

    fn matches(&mut self, input: &MotionInput, what: &str) {
        self.integer(i64::from(input.relative_count), what);
        self.integer(input.matches.len() as i64, what);
        for r#match in &input.matches {
            self.number(r#match.reference_x, what);
            self.number(r#match.reference_y, what);
            self.number(r#match.reference_z, what);
            self.number(r#match.current_x, what);
            self.number(r#match.current_y, what);
            self.number(r#match.current_z, what);
            self.number(r#match.confidence, what);
            self.number(r#match.reference_azimuth, what);
        }
    }
}

#[test]
fn the_image_chain_matches_the_csharp_engine_value_by_value() {
    const TEST: &str = "the_image_chain_matches_the_csharp_engine_value_by_value";
    const FRAMES: i32 = 9;
    const DISPARITY: i32 = 8;
    let Some(path) = stabilization_oracle::data_file(TEST, "chain.bin") else {
        return;
    };
    let mut c = Comparison::open(&path);
    let none = CancellationToken::none();
    let model = model();
    let geometry = ImageStabilizationGeometry::new(&model);
    let rate = Rational::new(24000, 1001);
    let fps = rate.to_double();
    let timing = frame_rate_ratio(fps);
    let drift_span = 3.max((5.0 * timing).round() as i32);
    let scale = 1.0_f64.min(1.0 / timing);
    let short_displacement =
        displacement_limit(4.0 * scale * (std::f64::consts::PI / 180.0), model.frame_width_pixels / 2);
    let long_displacement = displacement_limit(5.0 * scale * (std::f64::consts::PI / 180.0), model.frame_width_pixels / 2);

    for eye in [&model.left_eye, &model.right_eye] {
        c.number(eye.center_x_pixels, "model");
        c.number(eye.center_y_pixels, "model");
        c.number(eye.radius_90_pixels, "model");
        c.number(eye.magnify_horizontal, "model");
        c.number(eye.magnify_vertical, "model");
        c.number(eye.yaw_degrees, "model");
        c.number(eye.pitch_degrees, "model");
        c.number(eye.roll_degrees, "model");
    }

    c.number(model.fov_degrees, "model");
    c.number(model.baseline_millimetres, "model");
    c.number(model.sensor_width_millimetres, "model");
    c.number(model.sensor_height_millimetres, "model");
    for &coefficient in model.distortion_percent_coefficients.as_slice() {
        c.number(coefficient, "model");
    }

    let inverse_radius = create_inverse_radius(&model.distortion_percent_coefficients);
    c.integer(inverse_radius.len() as i64, "inverse radius");
    for &value in &inverse_radius {
        c.number(value, "inverse radius");
    }

    c.integer(i64::from(drift_span), "drift span");
    c.number(short_displacement, "short displacement");
    c.number(long_displacement, "long displacement");

    let mut analysis = StabilizationAnalysis::new(&model, fps).unwrap();
    let measured: Vec<Vector3> = (0..FRAMES).map(gyro).collect();
    let motion = HybridGyroTrajectory::start_recording(&measured, rate, 1, &none).unwrap();
    let mut hybrid = HybridOpticalAnalysis::new(&model, motion, fps, 1);
    let mut history: Vec<TrackingFrame> = Vec::new();

    for index in 0..FRAMES {
        let luma = generate(index, DISPARITY);
        let mut checksum = 14695981039346656037_u64;
        for value in &luma {
            checksum = (checksum ^ u64::from(value.to_bits())).wrapping_mul(1099511628211);
        }

        c.integer(checksum as i64, "the synthetic frame");

        let stereo = stabilization_features::extract(&luma, WIDTH, HEIGHT, &none).unwrap();
        c.eye(&stereo.sensor_right, "features of the sensor's right image");
        c.eye(&stereo.sensor_left, "features of the sensor's left image");
        let (left, right) = geometry.project(&stereo, &none).unwrap();
        for half in [&left, &right] {
            c.integer(half.len() as i64, "projections");
            for projection in half.iter() {
                c.number(projection.epipolar, "projection epipolar");
                c.number(projection.angle, "projection angle");
            }
        }

        let links =
            stabilization_matcher::match_stereo(&stereo.sensor_left, &stereo.sensor_right, &left, &right, &none).unwrap();
        c.integer(links.len() as i64, "stereo links");
        for link in &links {
            c.integer(i64::from(link.query), "link");
            c.integer(i64::from(link.target), "link");
            c.integer(i64::from(link.distance), "link");
            c.integer(i64::from(link.second_distance), "link");
            c.integer(i64::from(link.ratio), "link");
        }

        let ranked = stabilization_ranking::rank(&stereo.sensor_left, &stereo.sensor_right, &links, &none).unwrap();
        c.integer(ranked.len() as i64, "ranked links");
        for link in &ranked {
            c.integer(i64::from(link.r#match.query), "ranked link");
            c.integer(i64::from(link.r#match.target), "ranked link");
            c.integer(i64::from(link.wide_score), "ranked link");
            c.integer(i64::from(link.narrow_score), "ranked link");
            c.integer(i64::from(link.nearby_count), "ranked link");
            c.integer(i64::from(link.support_score), "ranked link");
            c.integer(i64::from(link.rank), "ranked link");
        }

        let depths = geometry.triangulate(&stereo, &ranked, &none).unwrap();
        c.integer(depths.len() as i64, "depths");
        for depth in &depths {
            c.integer(i64::from(depth.is_some()), "depth");
            if let Some(point) = depth {
                c.ray(*point, "triangulated point");
            }
        }

        let current = TrackingFrame { features: stereo.sensor_left.clone(), depths: depths.into() };
        assert_eq!(current, geometry.extract_frame(&luma, &none).unwrap(), "ExtractFrame of frame {index}");
        history.push(current.clone());
        if index > 0 {
            let (input, temporal, pairs) =
                geometry.match_frames(&history[index as usize - 1], &current, short_displacement, &none).unwrap();
            c.integer(i64::from(temporal), "short temporal links");
            c.pairs(&pairs, "short pair");
            c.matches(&input, "short match");
            c.integer(i64::from(input.is_sufficient()), "short input is sufficient");
            if input.is_sufficient() {
                let center = find_short_center(
                    &input.matches,
                    input.relative_count,
                    fps,
                    &none,
                    Some(&mut |axis, step, candidate, score| {
                        c.integer(i64::from(axis), "axis");
                        c.integer(i64::from(step), "step");
                        c.angles(candidate, "grid candidate");
                        c.sample(score, "grid score");
                    }),
                )
                .unwrap();
                c.angles(center, "short center");
                let increment = refine_short(
                    &input.matches,
                    input.relative_count,
                    center,
                    Angles::from_degrees(1.0, 1.0, 0.7),
                    &none,
                    Some(&mut |angles, sample| {
                        c.angles(angles, "short refinement candidate");
                        c.sample(sample, "short refinement score");
                    }),
                )
                .unwrap();
                c.angles(increment, "short increment");
                let seed = center * 0.5;
                let fit = fit_hybrid(
                    &input.matches,
                    input.relative_count,
                    seed,
                    fps,
                    false,
                    &none,
                    Some(&mut |angles, sample| {
                        c.angles(angles, "short hybrid candidate");
                        c.sample(sample, "short hybrid score");
                    }),
                )
                .unwrap();
                c.angles(fit, "short hybrid fit");
                // The verified hybrid rate takes the other range of the second search.
                c.angles(
                    fit_hybrid(&input.matches, input.relative_count, seed, 30000.0 / 1001.0, false, &none, None).unwrap(),
                    "short hybrid fit at 29.97",
                );
            }
        }

        if index > 0 && index % drift_span == 0 {
            let (input, temporal, pairs) = geometry
                .match_frames(&history[(index - drift_span) as usize], &current, long_displacement, &none)
                .unwrap();
            c.integer(i64::from(temporal), "long temporal links");
            c.pairs(&pairs, "long pair");
            c.matches(&input, "long match");
            c.integer(i64::from(input.is_sufficient()), "long input is sufficient");
            if input.is_sufficient() {
                let center = Angles::from_degrees(0.3, -0.1, 0.05) * f64::from(index);
                let refined = refine_long(
                    &input.matches,
                    input.relative_count,
                    center,
                    Angles::from_degrees(1.0, 1.0, 1.0),
                    &none,
                    Some(&mut |angles, sample| {
                        c.angles(angles, "long refinement candidate");
                        c.sample(sample, "long refinement score");
                    }),
                )
                .unwrap();
                c.angles(refined, "long fit");
                // Below the seed separation the long fit keeps the random seeds of the short one.
                c.angles(
                    refine_long(
                        &input.matches,
                        input.relative_count,
                        Angles::from_degrees(0.01, 0.02, -0.03),
                        Angles::from_degrees(1.0, 1.0, 1.0),
                        &none,
                        None,
                    )
                    .unwrap(),
                    "long fit around a small center",
                );
                let fit = fit_hybrid(
                    &input.matches,
                    input.relative_count,
                    center * 0.25,
                    fps,
                    true,
                    &none,
                    Some(&mut |angles, sample| {
                        c.angles(angles, "long hybrid candidate");
                        c.sample(sample, "long hybrid score");
                    }),
                )
                .unwrap();
                c.angles(fit, "long hybrid fit");
            }
        }

        analysis
            .add_frame(
                &luma,
                &none,
                Some(&mut |stage: Stage| {
                    c.integer(i64::from(stage.frame), "stage frame");
                    c.integer(i64::from(stage.is_long), "stage is long");
                    c.integer(i64::from(stage.temporal), "stage temporal");
                    c.integer(stage.pairs.len() as i64, "stage pairs");
                    c.integer(stage.input.matches.len() as i64, "stage matches");
                    c.integer(i64::from(stage.input.relative_count), "stage relative count");
                    c.angles(stage.center, "stage center");
                    c.angles(stage.estimate, "stage estimate");
                }),
            )
            .unwrap();
        c.integer(analysis.path().len() as i64, "path length");
        for &angles in analysis.path() {
            c.angles(angles, "path");
        }

        hybrid.add_frame(&luma, index, &none).unwrap();
        if index > 0 {
            c.angles(hybrid.motion().debiased_interval_angle(index - 1, index).unwrap(), "debiased gyro interval");
            c.angles(hybrid.motion().fused_interval_angle(0, index).unwrap(), "fused interval");
        }
    }

    let trajectory = hybrid.motion().to_trajectory().unwrap();
    c.integer(trajectory.frame_count() as i64, "trajectory frames");
    for frame in 0..trajectory.frame_count() {
        c.number(trajectory.path_pan()[frame], "trajectory pan");
        c.number(trajectory.path_tilt()[frame], "trajectory tilt");
        c.number(trajectory.path_roll()[frame], "trajectory roll");
    }

    c.finish("image chain");
}
