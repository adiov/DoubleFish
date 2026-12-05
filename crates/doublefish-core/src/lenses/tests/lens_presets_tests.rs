//! Port of tests/DoubleFish.Core.Tests/Lenses/LensPresetsTests.cs.
//!
//! The built-in presets, and how their frame-relative numbers turn into pixels at the frame
//! sizes cameras actually record.

use std::collections::HashSet;

use super::assert_in_range;
use crate::api::{CalibrationSource, ClipCalibrationResult, ConversionSettings, MediaInfo, Rational};
use crate::lenses::lens_presets;
use crate::support::test_support::assert_equal_precision;
use crate::TimeSpan;

fn create_source(width_pixels: i32, height_pixels: i32) -> MediaInfo {
    MediaInfo {
        path: "synthetic".to_string(),
        width: width_pixels,
        height: height_pixels,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        ..MediaInfo::default()
    }
}

const PLAUSIBLE_FRAME_SIZES: [(i32, i32); 8] =
    [(8192, 4096), (8192, 4320), (7680, 4320), (5952, 3140), (4096, 2160), (4096, 2048), (3840, 2160), (1920, 1080)];

#[test]
fn all_lists_the_named_lenses_first_then_the_generic_ones() {
    assert_eq!(
        vec![
            lens_presets::RF_52MM_ID,
            lens_presets::RF_S_39MM_ID,
            lens_presets::RF_714MM_WIDE_ID,
            lens_presets::GENERIC_180_ID,
            lens_presets::GENERIC_190_ID,
            lens_presets::GENERIC_200_ID,
        ],
        lens_presets::all().iter().map(|preset| preset.id.as_str()).collect::<Vec<_>>()
    );
}

#[test]
fn all_has_unique_ids_and_names_and_every_preset_says_it_is_approximate() {
    let all = lens_presets::all();
    assert_eq!(all.len(), all.iter().map(|preset| preset.id.to_lowercase()).collect::<HashSet<_>>().len());
    assert_eq!(all.len(), all.iter().map(|preset| preset.name.as_str()).collect::<HashSet<_>>().len());
    for preset in all {
        assert_eq!(preset.id.to_lowercase(), preset.id);
        assert!(!preset.id.contains(' '));
        assert!(preset.notes.contains("pproximate"));
    }
}

#[test]
fn fields_of_view_are_the_nominal_values_of_each_lens() {
    assert_eq!(190.0, lens_presets::find_by_id(lens_presets::RF_52MM_ID).unwrap().fov_degrees);
    assert_eq!(144.0, lens_presets::find_by_id(lens_presets::RF_S_39MM_ID).unwrap().fov_degrees);
    assert_eq!(180.0, lens_presets::find_by_id(lens_presets::GENERIC_180_ID).unwrap().fov_degrees);
    assert_eq!(190.0, lens_presets::find_by_id(lens_presets::GENERIC_190_ID).unwrap().fov_degrees);
    assert_eq!(200.0, lens_presets::find_by_id(lens_presets::GENERIC_200_ID).unwrap().fov_degrees);
}

#[test]
fn crossed_lenses_swap_eyes_generic_ones_do_not() {
    assert!(lens_presets::find_by_id(lens_presets::RF_52MM_ID).unwrap().swap_eyes);
    assert!(lens_presets::find_by_id(lens_presets::RF_S_39MM_ID).unwrap().swap_eyes);
    assert!(!lens_presets::find_by_id(lens_presets::GENERIC_180_ID).unwrap().swap_eyes);
}

#[test]
fn find_by_id_ignores_case_and_returns_null_for_unknown_ids() {
    let found = lens_presets::find_by_id(&lens_presets::RF_52MM_ID.to_uppercase()).unwrap();
    assert!(std::ptr::eq(&lens_presets::all()[0], found));
    assert!(lens_presets::find_by_id("no-such-lens").is_none());
}

#[test]
fn every_preset_gives_valid_default_settings_at_every_plausible_frame_size() {
    for (width_pixels, height_pixels) in PLAUSIBLE_FRAME_SIZES {
        let source = create_source(width_pixels, height_pixels);
        let width = f64::from(width_pixels);
        let height = f64::from(height_pixels);

        for preset in lens_presets::all() {
            let settings = ConversionSettings::create_default(&source, preset);

            // No errors and no "circle in the wrong half" warnings.
            assert!(settings.validate(Some(&source)).is_empty());

            if preset.is_single_fisheye {
                assert!(settings.is_single_fisheye);
                assert_eq!(width / 2.0, settings.left_eye.center_x_pixels);
                assert_eq!(height / 2.0, settings.left_eye.center_y_pixels);
                continue;
            }

            // Each circle sits in its own half, the two do not overlap, and
            // they are the same size.
            assert_in_range(settings.left_eye.center_x_pixels, 0.0, width / 2.0);
            assert_in_range(settings.right_eye.center_x_pixels, width / 2.0, width);
            assert!(
                settings.left_eye.center_x_pixels + settings.left_eye.radius_pixels
                    <= settings.right_eye.center_x_pixels - settings.right_eye.radius_pixels + 1e-6
            );
            assert_equal_precision(settings.left_eye.radius_pixels, settings.right_eye.radius_pixels, 6);

            // Close to the middle of the frame height (a lens may sit a little off).
            assert_in_range(settings.left_eye.center_y_pixels, 0.47 * height, 0.53 * height);
            assert_in_range(settings.right_eye.center_y_pixels, 0.47 * height, 0.53 * height);
            assert_eq!(preset.fov_degrees, settings.left_eye.fov_degrees);
            assert_eq!(preset.swap_eyes, settings.swap_eyes);
        }
    }
}

#[test]
fn rf_714mm_preset_is_suggested_only_at_its_wide_setting() {
    for (focal_length, expected) in [(Some(7.0), true), (Some(14.0), false), (None, false)] {
        let calibration = ClipCalibrationResult {
            source: CalibrationSource::None,
            lens_name: Some("RF7-14mm F2.8-3.5 L FISHEYE STM".to_string()),
            focal_length_millimetres: focal_length,
            ..ClipCalibrationResult::default()
        };

        let suggested_id = lens_presets::suggest_for(&calibration).map(|preset| preset.id.as_str());
        assert_eq!(expected, suggested_id == Some(lens_presets::RF_714MM_WIDE_ID), "{focal_length:?}");
    }
}

#[test]
fn circles_scale_with_the_frame_width() {
    for (width_pixels, height_pixels) in PLAUSIBLE_FRAME_SIZES {
        let preset = lens_presets::find_by_id(lens_presets::RF_52MM_ID).unwrap();

        let circles = preset.to_pixels(width_pixels, height_pixels);

        assert_equal_precision(0.25 * f64::from(width_pixels), circles.left.center_x_pixels, 6);
        assert_equal_precision(0.75 * f64::from(width_pixels), circles.right.center_x_pixels, 6);
        assert_equal_precision(0.24 * f64::from(width_pixels), circles.left.radius_pixels, 6);
        assert_equal_precision(0.5 * f64::from(height_pixels), circles.right.center_y_pixels, 6);
    }
}

#[test]
fn default_output_size_matches_source_detail_on_an_eight_k_full_frame_clip() {
    let preset = lens_presets::find_by_id(lens_presets::RF_52MM_ID).unwrap();

    let settings = ConversionSettings::create_default(&create_source(8192, 4320), preset);

    // Diameter 2 x 0.24 x 8192 = 3932.16 px for 190 degrees, so 180
    // degrees are 3725.2 px, rounded to a multiple of 16.
    assert_eq!(3728, settings.output_eye_size_pixels);
}

#[test]
fn rfs_39mm_preset_scale_follows_the_focal_length_not_the_lit_circle() {
    // Regression: the preset used to pair the radius of the LIT circle
    // (about 894 px at 3840 wide) with the nominal 144 degrees, which
    // made the picture about 6% too large. An equidistant 3.9 mm lens
    // images 72 degrees at 3.9 mm x 72 degrees in radians = 4.90 mm, on a
    // 22.3 mm wide sensor recorded 3840 pixels wide: 844 px.
    let preset = lens_presets::find_by_id(lens_presets::RF_S_39MM_ID).unwrap();
    let expected_radius_pixels = 3.9 * (72.0 * std::f64::consts::PI / 180.0) / 22.3 * 3840.0;

    let circles = preset.to_pixels(3840, 2160);

    assert_in_range(circles.left.radius_pixels, expected_radius_pixels - 3.0, expected_radius_pixels + 3.0);
    assert_equal_precision(circles.left.radius_pixels, circles.right.radius_pixels, 9);
}

#[test]
fn rfs_39mm_preset_is_symmetric_and_near_the_circles_detected_on_a_four_k_sample() {
    // Circle detection on six frames of a public 3840 x 2160 camera
    // original gave centres (909, 1090) and (2893, 1053). The preset
    // keeps their distance apart but not that one unit's offsets: it is
    // symmetric about the middle of the frame, at one height.
    let preset = lens_presets::find_by_id(lens_presets::RF_S_39MM_ID).unwrap();

    let circles = preset.to_pixels(3840, 2160);

    assert_equal_precision(3840.0, circles.left.center_x_pixels + circles.right.center_x_pixels, 6);
    assert_equal_precision(1080.0, circles.left.center_y_pixels, 6);
    assert_equal_precision(1080.0, circles.right.center_y_pixels, 6);
    assert_in_range(circles.right.center_x_pixels - circles.left.center_x_pixels, 1984.0 - 5.0, 1984.0 + 5.0);

    const UNIT_OFFSET_TOLERANCE_PIXELS: f64 = 40.0;
    assert_in_range(circles.left.center_x_pixels, 909.0 - UNIT_OFFSET_TOLERANCE_PIXELS, 909.0 + UNIT_OFFSET_TOLERANCE_PIXELS);
    assert_in_range(circles.right.center_x_pixels, 2893.0 - UNIT_OFFSET_TOLERANCE_PIXELS, 2893.0 + UNIT_OFFSET_TOLERANCE_PIXELS);
}

#[test]
fn all_cannot_be_changed_by_the_caller() {
    // The list is shared by the whole process. The C# checks that a cast does not make it
    // writable (not an array, and the IList setter throws NotSupportedException); here the type
    // says so: a shared `&'static` slice has no way to write through it. What is left to check
    // is that every caller gets that one list.
    let all: &'static [crate::api::LensPreset] = lens_presets::all();
    assert!(std::ptr::eq(all, lens_presets::all()));
}
