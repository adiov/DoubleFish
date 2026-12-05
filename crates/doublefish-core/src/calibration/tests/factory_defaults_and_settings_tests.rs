//! Port of tests/DoubleFish.Core.Tests/Calibration/FactoryDefaultsAndSettingsTests.cs.
//!
//! The built-in lens designs, the lookup by lens name, and the conversion of a factory model into
//! ordinary conversion settings.

use super::synthetic_clip::{self, FRAME_HEIGHT, FRAME_WIDTH};
use crate::api::{
    self, CalibrationSource, ConversionSettings, ExportRequest, FactoryEyeModel, FactoryLensModel, MediaInfo, ProjectionMode,
    Rotation, ViewerEye,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults, Error};
use crate::support::test_support::assert_equal_precision;

fn clip_info(path: &str) -> MediaInfo {
    synthetic_clip::info(path, FRAME_WIDTH, FRAME_HEIGHT)
}

#[test]
fn known_lens_names_are_found() {
    for (lens_name, expected_fov_degrees) in [
        ("RF5.2mm F2.8 L DUAL FISHEYE", 190.0),
        ("RF-S3.9mm F3.5 STM DUAL FISHEYE", 140.0),
        ("rf-s 3.9mm f3.5 stm dual fisheye", 140.0),
        ("RF-S7.8mm F4 STM DUAL", 63.0),
    ] {
        let design = factory_lens_defaults::find_by_lens_name(Some(lens_name));

        let design = design.unwrap_or_else(|| panic!("{lens_name} was not found"));
        assert_eq!(expected_fov_degrees, design.fov_degrees);
    }
}

#[test]
fn other_lens_names_are_not_found() {
    for lens_name in [
        None,
        Some(""),
        Some("   "),
        Some("RF50mm F1.8 STM"),
        Some("RF5.2mm F2.8 L"), // without "DUAL" it is not one of ours
        Some("RF-S18-45mm F4.5-6.3 IS STM"),
    ] {
        assert!(factory_lens_defaults::find_by_lens_name(lens_name).is_none(), "{lens_name:?}");
    }
}

#[test]
fn every_design_finds_itself_by_its_own_name() {
    assert_eq!(3, factory_lens_defaults::all().len());
    for design in factory_lens_defaults::all() {
        let found = factory_lens_defaults::find_by_lens_name(Some(&design.lens_name)).expect("the design is found");
        assert!(std::ptr::eq(design, found));
    }
}

#[test]
fn design_model_for_the_rf_s39_has_symmetric_centres_and_no_per_unit_values() {
    let model = factory_lens_defaults::create_model(
        factory_lens_defaults::rf_s_39mm_dual_fisheye(),
        3840,
        2160,
        Some(22.32),
        Some(12.55128),
    )
    .unwrap();

    // Pitch 5812.5 nm: centres at (11.16 +/- 5.9) mm and 6.27564 mm; radius at 90 degrees 9.43108 mm x 90/140.
    assert_eq!(CalibrationSource::LensDefault, model.source);
    assert_equal_precision(2935.0538, model.left_eye.center_x_pixels, 3);
    assert_equal_precision(904.9462, model.right_eye.center_x_pixels, 3);
    assert_equal_precision(1079.68, model.left_eye.center_y_pixels, 3);
    assert_equal_precision(1079.68, model.right_eye.center_y_pixels, 3);
    assert_equal_precision(1043.0688, model.left_eye.radius_90_pixels, 3);
    assert!(model.left_eye_is_right_half_of_frame);
    assert_eq!(1.0, model.left_eye.magnify_horizontal);
    assert_eq!(1.0, model.right_eye.magnify_vertical);
    assert_equal_precision(0.0, model.left_eye.yaw_degrees, 12);
    assert_equal_precision(0.0, model.left_eye.roll_degrees, 12);
    assert_equal_precision(60.0, model.baseline_millimetres, 9);
    assert!(model.camera_roll_degrees.is_none());
    assert!(model.get_auto_horizon(true, true).is_none());

    // The polynomial at the edge of the field (t = 1) is 1 + (sum of coefficients)/100 = 0.971162.
    assert_equal_precision(0.971162, model.distortion_percent_coefficients.distortion_factor(1.0), 6);
}

#[test]
fn design_model_for_the_rf52_uses_the_typical_sensor_when_none_is_given() {
    let model = factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), 8192, 4320, None, None).unwrap();

    // 36 mm over 8192 px: 4394.53 nm per pixel. Centres at (18 +/- 9.25) mm; mid height.
    let pitch_millimetres = 36.0 / 8192.0;
    assert_equal_precision(36.0, model.sensor_width_millimetres, 9);
    assert_equal_precision(36.0 * 4320.0 / 8192.0, model.sensor_height_millimetres, 9);
    assert_equal_precision(27.25 / pitch_millimetres, model.left_eye.center_x_pixels, 6);
    assert_equal_precision(8.75 / pitch_millimetres, model.right_eye.center_x_pixels, 6);
    assert_equal_precision(2160.0, model.left_eye.center_y_pixels, 6);
    assert_equal_precision(17.060578 * 90.0 / 190.0 / pitch_millimetres, model.left_eye.radius_90_pixels, 6);
    assert_eq!(190.0, model.fov_degrees);
}

#[test]
fn every_design_has_an_image_that_grows_with_the_field_angle() {
    // A lens whose image radius stopped growing inside its field would be a typing mistake in the coefficients.
    for design in factory_lens_defaults::all() {
        let model = factory_lens_defaults::create_model(design, 4000, 2000, None, None).unwrap();
        let mut previous_radius = 0.0;
        let mut angle = 1.0;
        while angle <= design.fov_degrees / 2.0 {
            let radius = model.image_radius_pixels(ViewerEye::Left, angle);
            assert!(radius > previous_radius, "{}: the image radius does not grow at {angle} degrees.", design.lens_name);
            previous_radius = radius;
            angle += 1.0;
        }
    }
}

#[test]
fn calibrated_settings_put_each_eye_in_its_frame_half() {
    let model = FactoryLensModel {
        left_eye: FactoryEyeModel::new(2887.65, 1055.72, 1043.07, 1.0257, 1.0262, -0.003, 0.304, -0.093),
        right_eye: FactoryEyeModel::new(902.65, 1089.92, 1043.07, 1.0234, 1.0234, 0.079, 0.502, -0.082),
        ..factory_lens_defaults::create_model(
            factory_lens_defaults::rf_s_39mm_dual_fisheye(),
            3840,
            2160,
            Some(22.32),
            Some(12.55128),
        )
        .unwrap()
    };

    let settings = calibrated_settings::create(&clip_info("clip.mp4"), &model, ProjectionMode::Fast).unwrap();

    // "LeftEye" of the settings is the circle in the LEFT HALF of the frame: the viewer's right eye.
    // Model and settings share one coordinate convention (from the frame corner), so centres carry over unchanged.
    assert!(settings.swap_eyes);
    assert_equal_precision(902.65, settings.left_eye.center_x_pixels, 9);
    assert_equal_precision(1089.92, settings.left_eye.center_y_pixels, 9);
    assert_eq!(0.079, settings.left_eye.yaw_degrees);
    assert_eq!(0.502, settings.left_eye.pitch_degrees);
    assert_eq!(-0.082, settings.left_eye.roll_degrees);
    assert_equal_precision(2887.65, settings.right_eye.center_x_pixels, 9);
    assert_eq!(0.304, settings.right_eye.pitch_degrees);
    assert_eq!(140.0, settings.left_eye.fov_degrees);
    assert_eq!(140.0, settings.right_eye.fov_degrees);

    // The fitted circle is close to, and a little larger than, the nominal 140 degree circle (811 px).
    assert!((811.0..=820.0).contains(&settings.right_eye.radius_pixels));
    assert!((811.0..=820.0).contains(&settings.left_eye.radius_pixels));

    assert_eq!(Rotation::NONE, settings.horizon);
    assert_eq!(
        ConversionSettings::recommend_output_eye_size_pixels(&settings.left_eye, &settings.right_eye),
        settings.output_eye_size_pixels
    );
    assert!(!settings.validate(Some(&clip_info("clip.mp4"))).iter().any(api::SettingsProblem::is_error));
    assert!(settings.validate(Some(&clip_info("clip.mp4"))).is_empty());
}

#[test]
fn calibrated_settings_scale_the_model_to_the_clip_and_refuse_another_shape() {
    let model = factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), 3840, 2160, None, None).unwrap();

    let full = calibrated_settings::create(&clip_info("clip.mp4"), &model, ProjectionMode::Fast).unwrap();
    let half = calibrated_settings::create(&synthetic_clip::info("proxy.mp4", 1920, 1080), &model, ProjectionMode::Fast).unwrap();

    assert_equal_precision(full.left_eye.center_x_pixels / 2.0, half.left_eye.center_x_pixels, 9);
    assert_equal_precision(full.left_eye.center_y_pixels / 2.0, half.left_eye.center_y_pixels, 9);
    assert_equal_precision(full.left_eye.radius_pixels / 2.0, half.left_eye.radius_pixels, 6);

    let refused = calibrated_settings::create(&synthetic_clip::info("square.mp4", 2160, 2160), &model, ProjectionMode::Fast);
    assert!(matches!(refused, Err(Error::Api(api::Error::Argument { .. }))));
}

#[test]
fn r5c_mp4_uses_the_standard_equirectangular_raster() {
    for (width, height, codec, expected_eye_size) in [
        (3840, 2160, "h264", 2048),
        (3840, 2160, "hevc", 2048),
        (4096, 2160, "hevc", 2048),
        (7680, 4320, "hevc", 4096),
        (8192, 4320, "hevc", 4096),
    ] {
        let source = MediaInfo { video_codec: codec.to_string(), ..synthetic_clip::info("clip.MP4", width, height) };
        let model = FactoryLensModel {
            source: CalibrationSource::ClipMetadata,
            is_eos_r5c: true,
            ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), width, height, None, None).unwrap()
        };
        let defaults = calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap();

        assert_eq!(expected_eye_size, defaults.output_eye_size_pixels);
        assert_eq!(
            expected_eye_size,
            ExportRequest::recommend_output_eye_size_pixels(&source, &ConversionSettings { output_eye_size_pixels: 1024, ..defaults })
        );
    }
}

#[test]
fn other_sources_keep_their_calibrated_recommendation() {
    for (path, codec, is_eos_r5c, calibration_source) in [
        ("clip.mp4", "h264", false, CalibrationSource::ClipMetadata),
        ("clip.mp4", "hevc", true, CalibrationSource::LensDefault),
        ("clip.mov", "hevc", true, CalibrationSource::ClipMetadata),
    ] {
        let source = MediaInfo { video_codec: codec.to_string(), ..synthetic_clip::info(path, 3840, 2160) };
        let model = FactoryLensModel {
            source: calibration_source,
            is_eos_r5c,
            ..factory_lens_defaults::create_model(
                factory_lens_defaults::rf_52mm_dual_fisheye(),
                source.width,
                source.height,
                None,
                None,
            )
            .unwrap()
        };
        let defaults = calibrated_settings::create(&source, &model, ProjectionMode::Fast).unwrap();

        assert_eq!(
            ConversionSettings::recommend_output_eye_size_pixels(&defaults.left_eye, &defaults.right_eye),
            defaults.output_eye_size_pixels
        );
        assert_eq!(defaults.output_eye_size_pixels, ExportRequest::recommend_output_eye_size_pixels(&source, &defaults));
    }
}

#[test]
fn calibrated_settings_with_uncrossed_layout_do_not_swap() {
    let crossed = factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), 3840, 2160, None, None).unwrap();
    let uncrossed = FactoryLensModel {
        left_eye: crossed.right_eye,
        right_eye: crossed.left_eye,
        left_eye_is_right_half_of_frame: false,
        ..crossed
    };

    let settings = calibrated_settings::create(&clip_info("clip.mp4"), &uncrossed, ProjectionMode::Fast).unwrap();

    assert!(!settings.swap_eyes);
    assert!(settings.left_eye.center_x_pixels < settings.right_eye.center_x_pixels);
}
