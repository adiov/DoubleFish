//! Port of tests/DoubleFish.Core.Tests/Projection/FilterGraphBuilderTests.cs.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration, MediaInfo, Rotation};
use crate::projection::filter_graph_builder::{self, INPUT_LABEL, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::support::test_support::count_occurrences;

fn source_8k() -> MediaInfo {
    marker_frames::create_source(8192, 4320, "yuv422p10le", 10, Some("bt709"))
}

fn create_settings() -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(2048.0, 2160.0, 1900.0, 190.0),
        right_eye: EyeCalibration::new(6144.0, 2160.0, 1900.0, 190.0),
        output_eye_size_pixels: 4096,
        ..ConversionSettings::default()
    }
}

/// `FilterGraphBuilder.Build` with the C# default for the full-range flag.
fn build(source: &MediaInfo, settings: &ConversionSettings, purpose: FilterGraphPurpose, lut_path: Option<&str>) -> String {
    filter_graph_builder::build(source, settings, purpose, lut_path, false).unwrap()
}

#[test]
fn export_produces_the_expected_graph() {
    let graph = build(&source_8k(), &create_settings(), FilterGraphPurpose::EXPORT, None);

    assert_eq!(
        concat!(
            "[0:v]split=2[left_in][right_in];",
            "[left_in]crop=w=3800:h=3800:x=148:y=260,v360=input=fisheye:ih_fov=189.95:iv_fov=189.95:output=hequirect:w=4096:h=4096:interp=lanczos[left_eye];",
            "[right_in]crop=w=3800:h=3800:x=4244:y=260,v360=input=fisheye:ih_fov=189.95:iv_fov=189.95:output=hequirect:w=4096:h=4096:interp=lanczos[right_eye];",
            "[right_eye][left_eye]hstack=inputs=2[vout]"
        ),
        graph
    );
}

#[test]
fn graph_starts_at_the_input_label_and_ends_at_the_output_label() {
    let graph = build(&source_8k(), &create_settings(), FilterGraphPurpose::EXPORT, Some(r"C:\luts\look.cube"));

    assert!(graph.starts_with(INPUT_LABEL));
    assert!(graph.ends_with(OUTPUT_LABEL));
    assert_eq!(1, count_occurrences(&graph, OUTPUT_LABEL));
}

#[test]
fn swap_eyes_decides_which_source_half_goes_on_the_left_of_the_output() {
    let swapped =
        build(&source_8k(), &ConversionSettings { swap_eyes: true, ..create_settings() }, FilterGraphPurpose::EXPORT, None);
    let straight =
        build(&source_8k(), &ConversionSettings { swap_eyes: false, ..create_settings() }, FilterGraphPurpose::EXPORT, None);

    assert!(swapped.contains("[right_eye][left_eye]hstack=inputs=2"));
    assert!(straight.contains("[left_eye][right_eye]hstack=inputs=2"));
}

#[test]
fn rotation_is_written_in_v360s_convention_with_an_explicit_order() {
    let settings = ConversionSettings { horizon: Rotation::new(5.0, -3.0, 7.5), ..create_settings() };

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    // Same yaw and pitch, opposite roll, on both eyes.
    assert_eq!(2, count_occurrences(&graph, ":yaw=5:pitch=-3:roll=-7.5:rorder=ypr"));
}

#[test]
fn per_eye_offsets_only_affect_their_own_eye() {
    let mut settings = create_settings();
    settings.left_eye.yaw_degrees = 0.25;

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    assert_eq!(1, count_occurrences(&graph, ":yaw=0.25:pitch=0:roll=0:rorder=ypr"));
    assert_eq!(1, count_occurrences(&graph, "rorder="));
}

#[test]
fn off_centre_circle_is_padded_with_black_before_cropping() {
    let mut settings = create_settings();
    settings.right_eye.center_x_pixels = 6500.0;
    settings.right_eye.center_y_pixels = 2500.0;

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    // Square spans x 4600..8400 (208 beyond the frame) and y 600..4400 (80 beyond).
    assert!(graph.contains("[right_in]pad=w=8400:h=4400:x=0:y=0:color=black,crop=w=3800:h=3800:x=4600:y=600,"));
    assert!(graph.contains("[left_in]crop="));
}

#[test]
fn moving_headset_projection_changes_only_the_sampling_kernel_in_both_eyes() {
    let settings = ConversionSettings { horizon: Rotation::new(1.0, 2.0, 3.0), ..create_settings() };
    let ordinary = build(&source_8k(), &settings, FilterGraphPurpose::preview(2880).unwrap(), None);
    let headset = build(&source_8k(), &settings, FilterGraphPurpose::headset_playback(2880).unwrap(), None);
    assert_eq!(ordinary.matches(":interp=lanczos").count(), 2);
    assert_eq!(headset, ordinary.replace(":interp=lanczos", ":interp=linear"));
}

#[test]
fn preview_is_the_same_graph_with_smaller_pictures() {
    let settings = ConversionSettings { horizon: Rotation::new(1.0, 2.0, 3.0), ..create_settings() };

    let export = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);
    let preview = build(&source_8k(), &settings, FilterGraphPurpose::preview(1920).unwrap(), None);

    // 960 px per eye; the 3800 px squares are shrunk to 960 x 190/180 = 1013.3 -> 1014.
    // v360's input angle counts pixel centre to pixel centre, so it
    // changes from 190 x 3799/3800 to 190 x 1013/1014.
    let expected_preview = export
        .replace(",v360=", ",scale=w=1014:h=1014:flags=bicubic,v360=")
        .replace("ih_fov=189.95:iv_fov=189.95", "ih_fov=189.812623:iv_fov=189.812623")
        .replace("w=4096:h=4096", "w=960:h=960");
    assert_eq!(expected_preview, preview);
}

#[test]
fn preview_eye_size_is_even_fits_the_maximum_width_and_is_never_larger_than_the_export() {
    for (max_width_pixels, expected_eye_size_pixels) in
        [(1920, 960), (1921, 960), (1001, 500), (1003, 500), (2, 2), (100000, 4096)]
    {
        let eye_size = filter_graph_builder::get_output_eye_size_pixels(
            &create_settings(),
            FilterGraphPurpose::preview(max_width_pixels).unwrap(),
        );

        assert_eq!(expected_eye_size_pixels, eye_size);
    }
}

#[test]
fn lut_is_applied_after_stacking_on_planar_rgb_of_the_source_bit_depth() {
    let graph = build(&source_8k(), &create_settings(), FilterGraphPurpose::EXPORT, Some(r"C:\luts\look.cube"));

    // The conversion to RGB is an explicit scale filter that names the
    // clip's matrix; nothing is left to FFmpeg's automatic converter.
    assert!(graph.ends_with(
        "hstack=inputs=2[sbs];[sbs]scale=in_color_matrix=bt709,format=gbrp10le,lut3d=file='C\\:/luts/look.cube':interp=tetrahedral[vout]"
    ));
}

#[test]
fn lut_defined_on_full_range_code_values_relabels_the_frames_as_full_range_before_the_conversion_to_rgb() {
    let graph = filter_graph_builder::build(
        &source_8k(),
        &create_settings(),
        FilterGraphPurpose::EXPORT,
        Some(r"C:\luts\look.cube"),
        true,
    )
    .unwrap();

    assert!(graph.contains("[sbs]setrange=pc,scale=in_range=pc:in_color_matrix=bt709,format=gbrp10le,lut3d="));
}

#[test]
fn lut_conversion_to_rgb_names_the_clips_matrix_the_way_the_scale_filter_spells_it() {
    for (color_matrix_tag, expected_part) in [
        ("bt2020nc", "scale=in_color_matrix=bt2020,"), // the scale filter's own spelling
        ("bt470bg", "scale=in_color_matrix=bt470,"),
        ("ycgco", "[sbs]format=gbrp10le,"), // no name for it: FFmpeg follows the frames' tag
    ] {
        let source = marker_frames::create_source(8192, 4320, "yuv422p10le", 10, Some(color_matrix_tag));

        let graph = build(&source, &create_settings(), FilterGraphPurpose::EXPORT, Some(r"C:\luts\look.cube"));

        assert!(graph.contains(expected_part), "{color_matrix_tag}: {graph}");
    }
}

#[test]
fn rotation_beyond_what_the_lens_sees_adds_a_lens_mask_in_the_sources_pixel_format() {
    // A 190 degree lens sees 95 degrees off axis. Turned by 8 degrees,
    // the output reaches 98 degrees off axis on one side.
    let settings = ConversionSettings { horizon: Rotation::new(8.0, 0.0, 0.0), ..create_settings() };

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    // Limited range 10 bit: black is code 64, neutral colour 512, "fully masked" 1023.
    // Circle of radius 1900 in a 3800 px square: axis at pixel 1899.5.
    const OUTSIDE: &str = "1023*clip((hypot((X/SW-1899.5)/1900,(Y/SH-1899.5)/1900)-1)*950+1,0,1)";
    let expected = format!(
        "[left_in]crop=w=3800:h=3800:x=148:y=260,format=yuv422p10le[left_picture];\
         color=c=black:s=3800x3800:r=1:d=1,format=yuv422p10le,geq=lum=64:cb=512:cr=512[left_black];\
         color=c=black:s=3800x3800:r=1:d=1,format=yuv422p10le,geq=lum='{OUTSIDE}':cb='{OUTSIDE}':cr='{OUTSIDE}'[left_mask];\
         [left_picture][left_black][left_mask]maskedmerge,v360=input=fisheye:"
    );
    assert!(graph.contains(&expected), "{graph}");
    assert!(graph.contains("[right_picture][right_black][right_mask]maskedmerge,v360="));
}

#[test]
fn lens_mask_is_added_exactly_when_the_output_can_see_past_the_lens() {
    for (fov_degrees, yaw, pitch, roll, expect_mask) in [
        (190.0, 0.0, 0.0, 0.0, false),  // sees 95 degrees, output needs 90
        (190.0, 3.0, 4.0, 0.0, false),  // turned exactly 5 degrees: still inside
        (190.0, 4.0, 4.0, 0.0, true),   // turned 5.65 degrees: 0.65 degrees beyond the lens
        (190.0, 0.0, 0.0, 45.0, false), // rolling does not move the centre of the view
        (180.0, 0.0, 0.0, 0.0, false),
        (180.0, 0.5, 0.0, 0.0, true),
        (144.0, 0.0, 0.0, 0.0, true), // the 3.9 mm lens always needs it
    ] {
        let settings = ConversionSettings {
            left_eye: EyeCalibration::new(2048.0, 2160.0, 1900.0, fov_degrees),
            right_eye: EyeCalibration::new(6144.0, 2160.0, 1900.0, fov_degrees),
            horizon: Rotation::new(yaw, pitch, roll),
            output_eye_size_pixels: 4096,
            ..ConversionSettings::default()
        };

        let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

        assert_eq!(if expect_mask { 2 } else { 0 }, count_occurrences(&graph, "maskedmerge"), "{fov_degrees} {yaw} {pitch} {roll}");
    }
}

#[test]
fn fractional_circle_centre_is_made_up_for_by_a_small_turn_different_for_each_eye() {
    // Centres at .3 / .7 and .6 / .2 of a pixel: the crops are centred on
    // 2048,2161 and 6145,2160, and the rest becomes yaw and pitch.
    // One source pixel is 190 / 3800 = 0.05 degrees.
    let settings = ConversionSettings {
        left_eye: EyeCalibration::new(2048.3, 2160.7, 1900.0, 190.0),
        right_eye: EyeCalibration::new(6144.6, 2160.2, 1900.0, 190.0),
        output_eye_size_pixels: 4096,
        ..ConversionSettings::default()
    };

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    // Left: 0.3 px right, 0.3 px up. Right: 0.4 px left, 0.2 px down.
    assert!(graph.contains(":yaw=0.015:pitch=0.015:roll=0:rorder=ypr[left_eye]"), "{graph}");
    assert!(graph.contains(":yaw=-0.02:pitch=-0.01:roll=0:rorder=ypr[right_eye]"), "{graph}");
}

#[test]
fn without_a_lut_the_full_range_flag_changes_nothing() {
    let plain = build(&source_8k(), &create_settings(), FilterGraphPurpose::EXPORT, None);
    let flagged =
        filter_graph_builder::build(&source_8k(), &create_settings(), FilterGraphPurpose::EXPORT, None, true).unwrap();

    assert_eq!(plain, flagged);
}

#[test]
fn lut_on_8_bit_source_without_a_matrix_tag_assumes_bt709_and_uses_8_bit_rgb() {
    let untagged = marker_frames::create_source(3840, 1920, "yuv420p", 8, None);
    let settings = ConversionSettings {
        left_eye: EyeCalibration::new(960.0, 960.0, 900.0, 180.0),
        right_eye: EyeCalibration::new(2880.0, 960.0, 900.0, 180.0),
        output_eye_size_pixels: 1920,
        ..ConversionSettings::default()
    };

    let graph = build(&untagged, &settings, FilterGraphPurpose::EXPORT, Some(r"C:\luts\look.cube"));

    assert!(graph.contains("[sbs]scale=in_color_matrix=bt709,format=gbrp,lut3d="));
    assert!(!graph.contains("in_range"));
}

/// The C# sets the thread's culture to German (which writes one and a half as "1,5"; a comma
/// would end the filter) around these assertions. Rust's formatting has no culture, so the
/// assertions stand alone.
#[test]
fn numbers_use_a_decimal_point_whatever_the_users_regional_settings() {
    let mut settings = ConversionSettings { horizon: Rotation::new(1.5, -2.25, 0.125), ..create_settings() };
    settings.left_eye.radius_pixels = 1900.4;

    let graph = build(&source_8k(), &settings, FilterGraphPurpose::EXPORT, None);

    assert!(graph.contains(":yaw=1.5:pitch=-2.25:roll=-0.125:"));
    assert!(graph.contains("ih_fov=189.910019")); // 190 x 3799 / 3800.8

    // The only commas are the ones between crop and v360, one per eye.
    assert_eq!(2, count_occurrences(&graph, ","));
}
