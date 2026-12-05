//! Port of tests/DoubleFish.Core.Tests/Projection/LensMaskModeTests.cs.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration, LensMaskMode, MediaInfo, ProjectionMode, Rotation};
use crate::calibration::tests::synthetic_clip;
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::lens_mask;
use crate::support::test_support::{assert_equal_precision, count_occurrences, ffmpeg_for_geometry_tests, ScratchFolder};

fn source_8k() -> MediaInfo {
    marker_frames::create_source(8192, 4320, "yuv422p10le", 10, Some("bt709"))
}

fn create_settings(fov_degrees: f64, mask: LensMaskMode, yaw_degrees: f64) -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(2048.0, 2160.0, 1900.0, fov_degrees),
        right_eye: EyeCalibration::new(6144.0, 2160.0, 1900.0, fov_degrees),
        horizon: Rotation::new(yaw_degrees, 0.0, 0.0),
        output_eye_size_pixels: 4096,
        lens_mask: mask,
        ..ConversionSettings::default()
    }
}

fn build(source: &MediaInfo, settings: &ConversionSettings, purpose: FilterGraphPurpose) -> String {
    filter_graph_builder::build(source, settings, purpose, None, false).unwrap()
}

#[test]
fn off_never_builds_a_mask() {
    for (fov_degrees, yaw_degrees) in [(144.0, 0.0), (190.0, 30.0)] {
        let graph = build(&source_8k(), &create_settings(fov_degrees, LensMaskMode::Off, yaw_degrees), FilterGraphPurpose::EXPORT);

        assert!(!graph.contains("maskedmerge"));
        assert!(!graph.contains("geq"));
    }
}

#[test]
fn feathered_uses_the_same_single_frame_mask_with_a_ramp_as_wide_as_the_fade() {
    // A 190 degree lens turned by 8 degrees: the output reaches 98
    // degrees off the lens axis, past both the edge (95) and the start
    // of the fade (93). The picture goes to v360 unshrunk.
    let sharp = build(&source_8k(), &create_settings(190.0, LensMaskMode::Automatic, 8.0), FilterGraphPurpose::EXPORT);
    let feathered = build(&source_8k(), &create_settings(190.0, LensMaskMode::Feathered, 8.0), FilterGraphPurpose::EXPORT);

    // Sharp: the ramp is 2 of the 1900 pixels from axis to edge, so the
    // "black" weight rises 950 times as fast as the distance in radii.
    const SHARP_WEIGHT: &str = "1023*clip((hypot((X/SW-1899.5)/1900,(Y/SH-1899.5)/1900)-1)*950+1,0,1)";

    // Feathered: the fade is 2 of the 95 degrees from axis to edge, and
    // in an ideal fisheye that is 2/95 of the radius: steepness 47.5.
    const FEATHERED_WEIGHT: &str = "1023*clip((hypot((X/SW-1899.5)/1900,(Y/SH-1899.5)/1900)-1)*47.5+1,0,1)";

    assert!(sharp.contains(SHARP_WEIGHT));
    assert!(feathered.contains(FEATHERED_WEIGHT));
    assert_eq!(sharp.replace(SHARP_WEIGHT, FEATHERED_WEIGHT), feathered);

    // One frame per mask and per black frame, for each eye: computed once, not per video frame.
    assert_eq!(4, count_occurrences(&feathered, "color=c=black:s=3800x3800:r=1:d=1"));
}

#[test]
fn feathered_is_built_exactly_when_the_fade_can_be_seen() {
    for (fov_degrees, yaw_degrees, expect_mask) in [
        (144.0, 0.0, true),  // fade from 70 to 72 degrees; the output reaches 90
        (190.0, 0.0, false), // fade from 93 to 95 degrees; the output reaches 90: nothing to see
        (190.0, 2.9, false), // output reaches 92.9
        (190.0, 3.1, true),  // output reaches 93.1: the start of the fade is visible
        (184.0, 0.0, false), // fade from 90 to 92: begins exactly where the output ends
        (183.0, 0.0, true),  // fade from 89.5: visible along the border of the output
    ] {
        let graph =
            build(&source_8k(), &create_settings(fov_degrees, LensMaskMode::Feathered, yaw_degrees), FilterGraphPurpose::EXPORT);

        assert_eq!(if expect_mask { 2 } else { 0 }, count_occurrences(&graph, "maskedmerge"), "{fov_degrees} {yaw_degrees}");
    }
}

#[test]
fn fade_width_in_pixels_follows_the_fade_angle() {
    for (mode, fov_degrees, edge_radius_pixels, expected_pixels) in [
        (LensMaskMode::Automatic, 140.0, 800.0, 2.0),
        (LensMaskMode::Feathered, 140.0, 700.0, 20.0), // 2 of 70 degrees = 1/35 of the radius
        (LensMaskMode::Feathered, 190.0, 950.0, 20.0), // 2 of 95 degrees
        (LensMaskMode::Feathered, 140.0, 35.0, 2.0),   // would be 1 px: never narrower than the sharp ramp
        (LensMaskMode::Feathered, 2.0, 100.0, 100.0),  // a lens narrower than the fade: the fade starts at the axis
    ] {
        assert_equal_precision(expected_pixels, lens_mask::get_fade_width_pixels(mode, fov_degrees, edge_radius_pixels), 9);
    }
}

#[test]
fn preview_fades_over_the_same_angle_in_its_smaller_picture() {
    // 512 px per eye: the 3800 px crop reaches v360 shrunk, and the ramp
    // steepness (radius / fade width) stays 35 because both shrink together.
    let graph = build(&source_8k(), &create_settings(140.0, LensMaskMode::Feathered, 0.0), FilterGraphPurpose::preview(1024).unwrap());

    assert_eq!(6, count_occurrences(&graph, ")-1)*35+1,0,1)"));
}

#[test]
fn fast_path_ignores_the_lens_model_except_through_the_settings_created_from_it() {
    let clip = MediaInfo {
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        ..synthetic_clip::info("clip.mp4", synthetic_clip::FRAME_WIDTH, synthetic_clip::FRAME_HEIGHT)
    };
    let model = factory_lens_defaults::create_model(
        factory_lens_defaults::rf_s_39mm_dual_fisheye(),
        3840,
        2160,
        Some(22.32),
        Some(12.55128),
    )
    .unwrap();
    let with_model = calibrated_settings::create(&clip, &model, ProjectionMode::Fast).unwrap();

    // `Enum.GetValues<LensMaskMode>()`.
    for mask in [LensMaskMode::Automatic, LensMaskMode::Off, LensMaskMode::Feathered] {
        let graph_with_model =
            build(&clip, &ConversionSettings { lens_mask: mask, ..with_model.clone() }, FilterGraphPurpose::EXPORT);
        let graph_without = build(
            &clip,
            &ConversionSettings { lens_mask: mask, lens_model: None, ..with_model.clone() },
            FilterGraphPurpose::EXPORT,
        );

        assert_eq!(graph_without, graph_with_model);
    }
}

#[test]
fn feathered_on_a_white_frame_is_whole_to_68_degrees_half_at_69_black_from_70() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "feathered_on_a_white_frame_is_whole_to_68_degrees_half_at_69_black_from_70",
    ) {
        return;
    }

    for (pixel_format, bit_depth, color_range) in [("yuv422p10le", 10, Some("pc")), ("yuv420p", 8, Some("tv")), ("rgb24", 8, None)] {
        // Four output pixels per degree, so the two degree fade spans 8 pixels.
        const EYE_SIZE_PIXELS: i32 = 720;
        const PIXELS_PER_DEGREE: f64 = EYE_SIZE_PIXELS as f64 / 180.0;
        let settings = ConversionSettings {
            left_eye: EyeCalibration::new(450.0, 450.0, 420.0, 140.0),
            right_eye: EyeCalibration::new(1350.0, 450.0, 420.0, 140.0),
            swap_eyes: false,
            output_eye_size_pixels: EYE_SIZE_PIXELS,
            lens_mask: LensMaskMode::Feathered,
            ..ConversionSettings::default()
        };

        let gray = convert_white_frame(1800, 900, pixel_format, bit_depth, color_range, &settings);

        // Along the horizontal line through the centre of each eye, the
        // output column is proportional to the angle from the lens axis.
        for eye_left_column in [0, EYE_SIZE_PIXELS] {
            for side in [-1.0, 1.0] {
                // Column c shows the angle (c + 0.5 - 360) / 4, so pixel
                // centres lie at whole quarters of a degree plus an eighth.
                let level_at = |degrees_off_axis: f64| -> f64 {
                    let column = ((f64::from(EYE_SIZE_PIXELS) / 2.0) - 0.5 + (side * degrees_off_axis * PIXELS_PER_DEGREE))
                        .round_ties_even() as i32;
                    f64::from(gray[(((EYE_SIZE_PIXELS / 2) * 2 * EYE_SIZE_PIXELS) + eye_left_column + column) as usize])
                };

                let place = format!("{pixel_format}, eye at column {eye_left_column}, side {side}");
                // "White" of a limited-range frame that is labelled full
                // range reads as 234, otherwise 255; take it from the centre.
                let white = level_at(0.125);
                assert!(white >= 225.0, "{place}: centre is {white}");
                assert!(level_at(60.125) >= white - 2.0, "{place}: 60 degrees");
                assert!(level_at(67.375) >= white - 6.0, "{place}: 67.375 degrees is {}", level_at(67.375));

                // On the fade the level is white x (70 - angle) / 2.
                const TOLERANCE: f64 = 15.0;
                let assert_in_range = |actual: f64, low: f64, high: f64| {
                    assert!(actual >= low && actual <= high, "{place}: {actual} is not in {low}..{high}");
                };
                assert_in_range(level_at(68.625), (white * 0.6875) - TOLERANCE, (white * 0.6875) + TOLERANCE);
                assert_in_range(level_at(69.125), (white * 0.4375) - TOLERANCE, (white * 0.4375) + TOLERANCE);
                assert_in_range(level_at(69.625), (white * 0.1875) - TOLERANCE, (white * 0.1875) + TOLERANCE);
                assert!(level_at(70.625) <= 3.0, "{place}: 70.625 degrees is {}", level_at(70.625));
                assert!(level_at(85.125) <= 2.0, "{place}: 85 degrees");
            }
        }
    }
}

fn convert_white_frame(
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    pixel_format: &str,
    bit_depth: i32,
    color_range: Option<&str>,
    settings: &ConversionSettings,
) -> Vec<u8> {
    let source = MediaInfo {
        color_range: color_range.map(str::to_string),
        ..marker_frames::create_source(frame_width_pixels, frame_height_pixels, pixel_format, bit_depth, Some("bt709"))
    };
    let graph = build(&source, settings, FilterGraphPurpose::EXPORT);

    let range_tag = color_range.map_or_else(String::new, |range| format!(",setrange={range}"));
    let white_source = format!("color=c=white:s={frame_width_pixels}x{frame_height_pixels}:r=10,format={pixel_format}{range_tag}");

    let scratch = ScratchFolder::new("LensMaskModeTests");
    let output_path = scratch.path_text_of("out.gray");
    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "lavfi",
        "-i",
        &white_source,
        "-filter_complex",
        &graph,
        "-map",
        OUTPUT_LABEL,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        &output_path,
    ]);

    let gray = std::fs::read(&output_path).unwrap();
    assert_eq!((2 * settings.output_eye_size_pixels * settings.output_eye_size_pixels) as usize, gray.len());
    gray
}
