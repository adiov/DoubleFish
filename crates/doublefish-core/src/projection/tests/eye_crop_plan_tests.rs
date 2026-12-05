//! Port of tests/DoubleFish.Core.Tests/Projection/EyeCropPlanTests.cs.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration};
use crate::lenses::lens_presets;
use crate::projection::eye_crop_plan::EyeCropPlan;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::Error;
use crate::support::test_support::assert_equal_precision;

fn assert_in_range(actual: f64, low: f64, high: f64) {
    assert!(actual >= low && actual <= high, "{actual} is not in {low}..{high}");
}

#[test]
fn circle_inside_the_frame_is_cropped_as_a_square_around_its_centre_without_padding() {
    let eye = EyeCalibration::new(2048.0, 2160.0, 1900.0, 190.0);

    let plan = EyeCropPlan::create(&eye, 8192, 4320).unwrap();

    assert!(!plan.needs_padding());
    assert_eq!(3800, plan.crop_width_pixels);
    assert_eq!(3800, plan.crop_height_pixels);
    assert_eq!(2048 - 1900, plan.crop_x_pixels);
    assert_eq!(2160 - 1900, plan.crop_y_pixels);
    assert_equal_precision(190.0, plan.horizontal_edge_to_edge_fov_degrees, 9);
    assert_equal_precision(190.0, plan.vertical_edge_to_edge_fov_degrees, 9);
}

#[test]
fn fractional_circle_gets_even_offsets_a_half_size_that_centres_it_and_a_field_of_view_to_match() {
    // Centre rounds to (600, 601), radius to 501.
    // Across: 600 - 501 = 99 is odd, so the half-width becomes 500 (the
    //         true radius 500.75 is below 501): x = 100, width 1000.
    // Down:   601 - 501 = 100 is even: y = 100, height 1002.
    let eye = EyeCalibration::new(600.3, 600.7, 500.75, 190.0);

    let plan = EyeCropPlan::create(&eye, 2400, 1200).unwrap();

    assert_eq!(100, plan.crop_x_pixels);
    assert_eq!(1000, plan.crop_width_pixels);
    assert_eq!(100, plan.crop_y_pixels);
    assert_eq!(1002, plan.crop_height_pixels);

    // The diameter 1001.5 px spans 190 degrees; each side spans its share.
    assert_equal_precision(190.0 * 1000.0 / 1001.5, plan.horizontal_edge_to_edge_fov_degrees, 9);
    assert_equal_precision(190.0 * 1002.0 / 1001.5, plan.vertical_edge_to_edge_fov_degrees, 9);
}

#[test]
fn any_circle_is_cropped_at_even_pixels_and_centred_to_within_half_a_pixel() {
    for (center_x, center_y, radius) in [
        (307.5, 273.5, 270.5),
        (909.1, 1090.2, 892.8),
        (2893.9, 1053.2, 895.1),
        (101.0, 77.0, 33.0),
        (100.49, 77.51, 33.49),
    ] {
        let eye = EyeCalibration::new(center_x, center_y, radius, 190.0);

        let plan = EyeCropPlan::create(&eye, 4000, 3000).unwrap();

        assert!(!plan.needs_padding());
        assert_eq!(0, plan.crop_x_pixels % 2);
        assert_eq!(0, plan.crop_y_pixels % 2);
        assert_eq!(0, plan.crop_width_pixels % 2);
        assert_eq!(0, plan.crop_height_pixels % 2);
        assert_in_range(f64::from(plan.crop_x_pixels) + (f64::from(plan.crop_width_pixels) / 2.0), center_x - 0.5, center_x + 0.5);
        assert_in_range(f64::from(plan.crop_y_pixels) + (f64::from(plan.crop_height_pixels) / 2.0), center_y - 0.5, center_y + 0.5);
        assert_in_range(f64::from(plan.crop_width_pixels), (2.0 * radius) - 3.0, (2.0 * radius) + 3.0);
        assert_in_range(f64::from(plan.crop_height_pixels), (2.0 * radius) - 3.0, (2.0 * radius) + 3.0);

        // Whatever size was cropped, the lens scale (degrees per pixel) is untouched.
        assert_equal_precision(
            190.0 / (2.0 * radius),
            plan.horizontal_edge_to_edge_fov_degrees / f64::from(plan.crop_width_pixels),
            12,
        );
        assert_equal_precision(
            190.0 / (2.0 * radius),
            plan.vertical_edge_to_edge_fov_degrees / f64::from(plan.crop_height_pixels),
            12,
        );
    }
}

#[test]
fn circle_leaving_the_frame_gets_even_black_borders_and_the_crop_moves_with_them() {
    // Centre (2001, 201), radius 300. The half-size becomes 301 on both
    // axes so that the edges are even: x 1700..2302 (frame is 2200
    // wide), y -100..502.
    let eye = EyeCalibration::new(2001.0, 201.0, 300.0, 180.0);

    let plan = EyeCropPlan::create(&eye, 2200, 1000).unwrap();

    assert!(plan.needs_padding());
    assert_eq!(0, plan.pad_left_pixels);
    assert_eq!(100, plan.pad_top_pixels);
    assert_eq!(102, plan.pad_right_pixels);
    assert_eq!(0, plan.pad_bottom_pixels);
    assert_eq!(1700, plan.crop_x_pixels);
    assert_eq!(0, plan.crop_y_pixels); // -100 in the frame, 0 after 100 px of padding
    assert_eq!(602, plan.crop_width_pixels);
    assert_eq!(602, plan.crop_height_pixels);
}

#[test]
fn v360_input_size_gives_one_source_pixel_per_output_pixel_at_the_centre_and_never_enlarges() {
    let eye = EyeCalibration::new(2048.0, 2160.0, 1900.0, 190.0);
    let plan = EyeCropPlan::create(&eye, 8192, 4320).unwrap();

    // 480 output pixels span 180 degrees, so 190 degrees need 506.67 -> 508.
    assert_eq!((508, 508), plan.get_v360_input_size_pixels(480));
    assert_eq!((3800, 3800), plan.get_v360_input_size_pixels(4096));
}

#[test]
fn v360_input_size_shrinks_only_when_that_removes_more_than_a_tenth_of_the_crop() {
    // Regression: exports at the recommended size used to get a
    // near-unity resample (for example 2048 -> 2044) in front of v360,
    // which cost about 6.5% edge contrast for no gain.
    for (output_eye_size_pixels, expected_size_pixels) in [
        (3584, 3800), // matching size 3783.1: a shrink by 16 px would only soften
        (3248, 3800), // matching size 3428.4 = 90.2% of the crop: still left alone
        (3232, 3412), // matching size 3411.6 = 89.8% of the crop: shrunk
        (1024, 1082), // far smaller output: shrunk (1080.9 -> 1082)
    ] {
        let eye = EyeCalibration::new(2048.0, 2160.0, 1900.0, 190.0);
        let plan = EyeCropPlan::create(&eye, 8192, 4320).unwrap();

        assert_eq!((expected_size_pixels, expected_size_pixels), plan.get_v360_input_size_pixels(output_eye_size_pixels));
    }
}

#[test]
fn default_settings_of_every_preset_do_not_shrink_before_the_remap() {
    for preset in lens_presets::all() {
        let source = marker_frames::create_source(4096, 2048, "yuv420p", 8, None);
        let settings = ConversionSettings::create_default(&source, preset);

        let graph = filter_graph_builder::build(&source, &settings, FilterGraphPurpose::EXPORT, None, false).unwrap();

        assert!(!graph.contains("scale="), "{}", preset.id);
    }
}

#[test]
fn fractional_centre_reports_how_far_the_crop_centre_is_off_in_pixels_and_degrees() {
    // Centre (902.65, 1089.92) rounds to (903, 1090): the true centre is
    // 0.35 px left of and 0.08 px above the crop centre. The lens scale
    // is 144 / (2 x 811.3) degrees per pixel.
    let eye = EyeCalibration::new(902.65, 1089.92, 811.3, 144.0);

    let plan = EyeCropPlan::create(&eye, 3840, 2160).unwrap();

    assert_equal_precision(-0.35, plan.axis_offset_x_pixels, 9);
    assert_equal_precision(-0.08, plan.axis_offset_y_pixels, 9);
    assert_equal_precision(-0.35 * 144.0 / 1622.6, plan.axis_offset_right_degrees(), 9);
    assert_equal_precision(-0.08 * 144.0 / 1622.6, plan.axis_offset_down_degrees(), 9);
}

#[test]
fn v360_input_fov_counts_pixel_centre_to_pixel_centre() {
    // v360 takes a fisheye input's field of view to span N - 1 pixel
    // steps (measured, see EyeCropPlan.GetV360InputFovDegrees).
    assert_equal_precision(190.0 * 3799.0 / 3800.0, EyeCropPlan::get_v360_input_fov_degrees(190.0, 3800).unwrap(), 9);
    assert_equal_precision(190.0 * 507.0 / 508.0, EyeCropPlan::get_v360_input_fov_degrees(190.0, 508).unwrap(), 9);
}

#[test]
fn v360_input_fov_is_limited_to_a_full_turn() {
    assert_equal_precision(360.0, EyeCropPlan::get_v360_input_fov_degrees(361.5, 100_000).unwrap(), 9);
    assert_equal_precision(361.5 * 199.0 / 200.0, EyeCropPlan::get_v360_input_fov_degrees(361.5, 200).unwrap(), 9);
}

#[test]
fn invalid_radius_is_rejected() {
    for radius_pixels in [0.0, -5.0, f64::NAN] {
        let eye = EyeCalibration::new(100.0, 100.0, radius_pixels, 190.0);

        assert!(matches!(EyeCropPlan::create(&eye, 800, 400), Err(Error::Argument { .. })));
    }
}
