//! Port of tests/DoubleFish.Core.Tests/Api/LensModelSettingsTests.cs.
//!
//! The settings that came with lens models: `ConversionSettings::lens_model`, `projection`,
//! `lens_mask`, what manual edits mean when a model is set, and the validation rules. No FFmpeg
//! needed.
//!
//! Not ported: `Validate_UnknownModes_AreErrors` (it casts the undefined numbers 7 and 9 to
//! `ProjectionMode` and `LensMaskMode`, which a Rust enum cannot hold).

use crate::api::{
    ConversionSettings, EyeCalibration, EyeCircle, EyeCircles, FactoryEyeModel, FactoryLensModel, LensMaskMode, MediaInfo,
    ProjectionMode, Rotation, ViewerEye,
};
use crate::calibration::tests::synthetic_clip::{self, FRAME_HEIGHT, FRAME_WIDTH};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::lenses::lens_presets;
use crate::support::test_support::assert_equal_precision;

fn clip() -> MediaInfo {
    synthetic_clip::info("clip.mp4", FRAME_WIDTH, FRAME_HEIGHT)
}

/// The RF-S 3.9mm design model with one unit's offsets, angles and magnification (the numbers of
/// the public sample clip, rounded) and a camera attitude of 0.2 degrees roll.
fn create_model() -> FactoryLensModel {
    FactoryLensModel {
        left_eye: FactoryEyeModel::new(2887.65, 1055.72, 1043.07, 1.0257, 1.0262, -0.003, 0.304, -0.093),
        right_eye: FactoryEyeModel::new(902.65, 1089.92, 1043.07, 1.0234, 1.0234, 0.079, 0.502, -0.082),
        camera_roll_degrees: Some(-0.2),
        camera_tilt_degrees: Some(0.0),
        ..factory_lens_defaults::create_model(
            factory_lens_defaults::rf_s_39mm_dual_fisheye(),
            3840,
            2160,
            Some(22.32),
            Some(12.55128),
        )
        .unwrap()
    }
}

/// `CalibratedSettings.Create(clip, model, projection)`.
fn create_settings(clip: &MediaInfo, model: &FactoryLensModel, projection: ProjectionMode) -> ConversionSettings {
    calibrated_settings::create(clip, model, projection).unwrap()
}

fn default_settings() -> ConversionSettings {
    ConversionSettings::create_default(&clip(), &lens_presets::all()[0])
}

#[test]
fn defaults_are_manual_circles_fast_projection_automatic_mask() {
    let settings = default_settings();

    assert!(settings.lens_model.is_none());
    assert_eq!(ProjectionMode::Fast, settings.projection);
    assert_eq!(LensMaskMode::Automatic, settings.lens_mask);
    assert!(settings.get_lens_model_with_edits().is_none());
    assert_eq!(0, ProjectionMode::Fast as i32);
    assert_eq!(1, ProjectionMode::Precise as i32);
    assert_eq!(0, LensMaskMode::Automatic as i32);
    assert_eq!(1, LensMaskMode::Off as i32);
    assert_eq!(2, LensMaskMode::Feathered as i32);
}

#[test]
fn create_keeps_the_model_and_otherwise_equals_what_it_produced_before() {
    let model = create_model();

    let settings = create_settings(&clip(), &model, ProjectionMode::Fast);

    // What Create produced before lens models were kept in the settings.
    let before = ConversionSettings {
        left_eye: model.equivalent_ideal_fisheye(ViewerEye::Right),
        right_eye: model.equivalent_ideal_fisheye(ViewerEye::Left),
        swap_eyes: true,
        output_eye_size_pixels: ConversionSettings::recommend_output_eye_size_pixels(
            &model.equivalent_ideal_fisheye(ViewerEye::Right),
            &model.equivalent_ideal_fisheye(ViewerEye::Left),
        ),
        ..ConversionSettings::default()
    };
    assert_eq!(before, ConversionSettings { lens_model: None, ..settings.clone() });
    // The C# keeps the very instance (`Assert.Same`); the Rust settings hold an equal copy.
    assert_eq!(Some(&model), settings.lens_model.as_ref());
    assert_eq!(ProjectionMode::Fast, settings.projection);
    assert!(settings.validate(Some(&clip())).is_empty());
}

#[test]
fn create_for_precise_projection_differs_only_in_the_mode_and_is_valid() {
    let model = create_model();

    let precise = create_settings(&clip(), &model, ProjectionMode::Precise);

    assert_eq!(
        ConversionSettings { projection: ProjectionMode::Precise, ..create_settings(&clip(), &model, ProjectionMode::Fast) },
        precise
    );
    assert!(precise.validate(Some(&clip())).is_empty());
    assert!(precise.validate(None).is_empty());
}

#[test]
fn create_stores_the_model_scaled_to_the_clip() {
    let proxy = synthetic_clip::info("proxy.mp4", 1920, 1080);

    let settings = create_settings(&proxy, &create_model(), ProjectionMode::Precise);

    let lens_model = settings.lens_model.as_ref().unwrap();
    assert_eq!(1920, lens_model.frame_width_pixels);
    assert_eq!(1080, lens_model.frame_height_pixels);
    assert_equal_precision(2887.65 / 2.0, lens_model.left_eye.center_x_pixels, 9);
    assert!(settings.validate(Some(&proxy)).is_empty());
}

#[test]
fn the_model_survives_manual_edits() {
    let settings = create_settings(&clip(), &create_model(), ProjectionMode::Fast);

    let edited = ConversionSettings {
        horizon: Rotation::new(1.0, 2.0, 3.0),
        left_eye: EyeCalibration { yaw_degrees: 0.9, ..settings.left_eye },
        swap_eyes: false,
        ..settings.clone()
    }
    .with_circle_centers(&EyeCircles::new(EyeCircle::new(900.0, 1080.0, 800.0), EyeCircle::new(2890.0, 1050.0, 800.0)));

    // `Assert.Same` in the C#.
    assert_eq!(settings.lens_model, edited.lens_model);
}

#[test]
fn without_edits_the_edited_model_is_the_model() {
    let model = create_model();

    let edited = create_settings(&clip(), &model, ProjectionMode::Fast).get_lens_model_with_edits();

    assert_eq!(Some(model), edited);
}

#[test]
fn edited_model_takes_centres_and_angles_from_the_frame_halves_and_keeps_scale_and_distortion() {
    let model = create_model();
    let settings = create_settings(&clip(), &model, ProjectionMode::Fast);

    // "LeftEye" of the settings is the LEFT HALF of the frame, which on
    // this lens is the viewer's RIGHT eye. Move its centre by (+14, +3)
    // pixels and replace its rotation (a parallax correction).
    let edited = ConversionSettings {
        left_eye: EyeCalibration {
            center_x_pixels: settings.left_eye.center_x_pixels + 14.0,
            center_y_pixels: settings.left_eye.center_y_pixels + 3.0,
            yaw_degrees: -0.821,
            pitch_degrees: 0.6,
            roll_degrees: 0.1,
            radius_pixels: 700.0, // has no meaning for the model
            fov_degrees: 150.0,   // has no meaning for the model
        },
        ..settings
    };

    let result = edited.get_lens_model_with_edits().unwrap();

    assert_eq!(model.left_eye, result.left_eye);
    assert_equal_precision(902.65 + 14.0, result.right_eye.center_x_pixels, 9);
    assert_equal_precision(1089.92 + 3.0, result.right_eye.center_y_pixels, 9);
    assert_eq!(-0.821, result.right_eye.yaw_degrees);
    assert_eq!(0.6, result.right_eye.pitch_degrees);
    assert_eq!(0.1, result.right_eye.roll_degrees);
    assert_eq!(model.right_eye.radius_90_pixels, result.right_eye.radius_90_pixels);
    assert_eq!(model.right_eye.magnify_horizontal, result.right_eye.magnify_horizontal);
    assert_eq!(model.right_eye.magnify_vertical, result.right_eye.magnify_vertical);
    assert_eq!(model.fov_degrees, result.fov_degrees);
    assert_eq!(model.distortion_percent_coefficients, result.distortion_percent_coefficients);
    assert!(result.left_eye_is_right_half_of_frame);
}

#[test]
fn edited_model_names_the_eyes_by_swap_eyes() {
    let model = create_model();
    let settings = ConversionSettings { swap_eyes: false, ..create_settings(&clip(), &model, ProjectionMode::Fast) };

    let result = settings.get_lens_model_with_edits().unwrap();

    // The user chose to show the left frame half to the left eye.
    assert!(!result.left_eye_is_right_half_of_frame);
    assert_eq!(model.right_eye, result.left_eye);
    assert_eq!(model.left_eye, result.right_eye);
    assert_eq!(ViewerEye::Left, result.eye_in_left_half_of_frame());
}

#[test]
fn edited_model_projects_like_the_fast_paths_circle_at_the_lens_axis() {
    // Both modes must agree on where the lens axis is: the direction that
    // the eye's rotation sends to "straight ahead" lands on the circle
    // centre of the settings.
    let settings = create_settings(&clip(), &create_model(), ProjectionMode::Fast);
    let settings = ConversionSettings {
        right_eye: EyeCalibration {
            center_x_pixels: 2900.0,
            yaw_degrees: 0.0,
            pitch_degrees: 0.0,
            roll_degrees: 0.0,
            ..settings.right_eye
        },
        ..settings
    };

    let result = settings.get_lens_model_with_edits().unwrap();
    let axis = result.project_to_source(ViewerEye::Left, 0.0, 0.0);

    assert_equal_precision(2900.0, axis.x_pixels, 9);
    assert_equal_precision(settings.right_eye.center_y_pixels, axis.y_pixels, 9);
}

#[test]
fn with_auto_horizon_sets_the_levelling_rotation_and_replaces_the_old_horizon() {
    let model = create_model();
    let settings =
        ConversionSettings { horizon: Rotation::new(5.0, 6.0, 7.0), ..create_settings(&clip(), &model, ProjectionMode::Fast) };

    let levelled = settings.with_auto_horizon(true, true);

    assert_eq!(model.get_auto_horizon(true, true), Some(levelled.horizon));
    assert!(!levelled.horizon.is_none());
    assert_eq!(ConversionSettings { horizon: levelled.horizon, ..settings.clone() }, levelled);
    assert_eq!(model.get_auto_horizon(true, false), Some(settings.with_auto_horizon(true, false).horizon));
}

#[test]
fn with_auto_horizon_both_switches_off_clears_the_horizon() {
    let settings = ConversionSettings {
        horizon: Rotation::new(5.0, 6.0, 7.0),
        ..create_settings(&clip(), &create_model(), ProjectionMode::Fast)
    };

    let horizon = settings.with_auto_horizon(false, false).horizon;

    assert_equal_precision(0.0, horizon.yaw_degrees, 12);
    assert_equal_precision(0.0, horizon.pitch_degrees, 12);
    assert_equal_precision(0.0, horizon.roll_degrees, 12);
}

#[test]
fn with_auto_horizon_with_nothing_to_level_from_changes_nothing() {
    let manual = ConversionSettings { horizon: Rotation::new(5.0, 6.0, 7.0), ..default_settings() };
    let no_attitude = ConversionSettings {
        horizon: Rotation::new(5.0, 6.0, 7.0),
        ..create_settings(&clip(), &FactoryLensModel { camera_roll_degrees: None, ..create_model() }, ProjectionMode::Fast)
    };
    let upside_down = ConversionSettings {
        horizon: Rotation::new(5.0, 6.0, 7.0),
        ..create_settings(&clip(), &FactoryLensModel { camera_roll_degrees: Some(179.0), ..create_model() }, ProjectionMode::Fast)
    };

    // The C# returns the same instance (`Assert.Same`); the Rust function returns an equal copy.
    assert_eq!(manual, manual.with_auto_horizon(true, true));
    assert_eq!(no_attitude, no_attitude.with_auto_horizon(true, true));
    assert_eq!(upside_down, upside_down.with_auto_horizon(true, true));
}

#[test]
fn validate_precise_projection_without_a_model_is_an_error() {
    let settings = ConversionSettings { projection: ProjectionMode::Precise, ..default_settings() };

    let problems = settings.validate(Some(&clip()));
    assert_eq!(1, problems.len());
    let problem = &problems[0];

    assert!(problem.is_error());
    assert_eq!("Projection", problem.field);
    assert!(!settings.is_valid(None));
}

#[test]
fn validate_precise_projection_with_a_model_for_another_frame_size_is_an_error() {
    let settings = create_settings(&clip(), &create_model(), ProjectionMode::Precise);
    let other_clip = synthetic_clip::info("other.mp4", 4096, 2160);

    let problems = settings.validate(Some(&other_clip));
    let lens_model_problems: Vec<_> = problems.iter().filter(|found| found.field == "LensModel").collect();
    assert_eq!(1, lens_model_problems.len());
    let problem = lens_model_problems[0];

    assert!(problem.is_error());
    assert!(problem.message.contains("3840 x 2160"));
    assert!(problem.message.contains("4096 x 2160"));

    // Fast projection does not use the model's geometry: no complaint.
    let fast = ConversionSettings { projection: ProjectionMode::Fast, ..settings };
    assert!(!fast.validate(Some(&other_clip)).iter().any(|found| found.field == "LensModel"));
}

#[test]
fn validate_precise_projection_warns_that_radius_and_fov_edits_are_ignored() {
    let settings = create_settings(&clip(), &create_model(), ProjectionMode::Precise);
    let edited = ConversionSettings {
        left_eye: EyeCalibration { radius_pixels: settings.left_eye.radius_pixels + 5.0, ..settings.left_eye },
        right_eye: EyeCalibration { fov_degrees: 144.0, ..settings.right_eye },
        ..settings
    };

    let problems = edited.validate(Some(&clip()));

    assert_eq!(2, problems.len());
    assert!(problems.iter().all(|problem| !problem.is_error()));
    assert!(problems.iter().any(|problem| problem.field == "LeftEye.RadiusPixels"));
    assert!(problems.iter().any(|problem| problem.field == "RightEye.FovDegrees"));
    assert!(edited.is_valid(Some(&clip())));

    // In fast projection radius and field of view are the lens: no warning.
    assert!(ConversionSettings { projection: ProjectionMode::Fast, ..edited }.validate(Some(&clip())).is_empty());
}

#[test]
fn validate_precise_projection_accepts_centre_angle_horizon_and_swap_edits() {
    let settings = create_settings(&clip(), &create_model(), ProjectionMode::Precise);
    let edited = ConversionSettings {
        left_eye: EyeCalibration {
            center_x_pixels: settings.left_eye.center_x_pixels + 14.0,
            yaw_degrees: -0.821,
            ..settings.left_eye
        },
        horizon: Rotation::new(0.0, 1.0, -0.2),
        lens_mask: LensMaskMode::Feathered,
        ..settings
    };

    assert!(edited.validate(Some(&clip())).is_empty());
}
