//! Port of tests/DoubleFish.Core.Tests/Projection/RotationConventionFFmpegTests.cs.
//!
//! Proves, with a real ffmpeg, that the filter graph honours the angle
//! convention of the application contract (`Rotation`): a dot is
//! drawn into a synthetic dual fisheye frame, the frame is converted, and
//! the dot's position in the output is measured.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration, Rotation};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::v360_rotation::V360Rotation;
use crate::projection::view_direction::ViewDirection;
use crate::support::dotnet_text;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};

const FRAME_WIDTH_PIXELS: i32 = 800;
const FRAME_HEIGHT_PIXELS: i32 = 400;
const EYE_SIZE_PIXELS: i32 = 360;

/// One output pixel spans 0.5 degrees; the dot's centre is measured well within that.
const TOLERANCE_DEGREES: f64 = 0.4;

const LEFT_LENS: EyeCalibration = EyeCalibration::new(200.0, 200.0, 190.0, 180.0);
const RIGHT_LENS: EyeCalibration = EyeCalibration::new(600.0, 200.0, 190.0, 180.0);

/// The C# defaults are the left lens of the class, no horizon rotation and no eye swap.
fn create_settings(left_lens: Option<EyeCalibration>, horizon: Option<Rotation>, swap_eyes: bool) -> ConversionSettings {
    ConversionSettings {
        left_eye: left_lens.unwrap_or(LEFT_LENS),
        right_eye: RIGHT_LENS,
        swap_eyes,
        horizon: horizon.unwrap_or(Rotation::NONE),
        output_eye_size_pixels: EYE_SIZE_PIXELS,
        ..ConversionSettings::default()
    }
}

/// Draws a dot at `lens_direction` in the left lens's
/// circle, converts the frame with the given settings and returns the
/// direction at which the dot appears in the chosen half of the output.
fn convert_marker(settings: &ConversionSettings, lens_direction: ViewDirection, measure_right_half: bool) -> ViewDirection {
    let scratch = ScratchFolder::new("RotationConventionFFmpegTests");
    let input_path = scratch.path_text_of("dual-fisheye.gray");
    let output_path = scratch.path_text_of("vr180.gray");

    let frame = marker_frames::draw_fisheye_marker(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, &settings.left_eye, lens_direction);
    std::fs::write(&input_path, frame).unwrap();

    let graph = filter_graph_builder::build(
        &marker_frames::create_source(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, "gray", 8, None),
        settings,
        FilterGraphPurpose::EXPORT,
        None,
        false,
    )
    .unwrap();

    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        &marker_frames::size_text(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS),
        "-i",
        &input_path,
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

    let output = std::fs::read(&output_path).unwrap();
    assert_eq!((2 * EYE_SIZE_PIXELS * EYE_SIZE_PIXELS) as usize, output.len());
    marker_frames::measure_marker_direction(&output, EYE_SIZE_PIXELS, measure_right_half)
}

#[track_caller]
fn assert_direction(expected_longitude_degrees: f64, expected_latitude_degrees: f64, actual: ViewDirection) {
    let expected = ViewDirection::from_longitude_latitude(expected_longitude_degrees, expected_latitude_degrees);
    let error_degrees = marker_frames::angle_between_degrees(expected, actual);
    assert!(
        error_degrees < TOLERANCE_DEGREES,
        "Expected longitude {expected_longitude_degrees:.2}, latitude {expected_latitude_degrees:.2}; \
         measured longitude {:.2}, latitude {:.2} ({error_degrees:.2} degrees off).",
        actual.longitude_degrees(),
        actual.latitude_degrees()
    );
}

#[test]
fn without_rotation_a_direction_keeps_its_longitude_and_latitude() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("without_rotation_a_direction_keeps_its_longitude_and_latitude") {
        return;
    }

    let seen = convert_marker(&create_settings(None, None, false), ViewDirection::from_longitude_latitude(25.0, 15.0), false);

    assert_direction(25.0, 15.0, seen);
}

#[test]
fn without_rotation_up_in_the_fisheye_is_up_in_the_output_and_right_is_right() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "without_rotation_up_in_the_fisheye_is_up_in_the_output_and_right_is_right",
    ) {
        return;
    }

    assert_direction(
        0.0,
        40.0,
        convert_marker(&create_settings(None, None, false), ViewDirection::from_longitude_latitude(0.0, 40.0), false),
    );
    assert_direction(
        40.0,
        0.0,
        convert_marker(&create_settings(None, None, false), ViewDirection::from_longitude_latitude(40.0, 0.0), false),
    );
}

#[test]
fn positive_yaw_looks_right_so_content_shifts_left() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("positive_yaw_looks_right_so_content_shifts_left") {
        return;
    }

    let settings = create_settings(None, Some(Rotation::new(15.0, 0.0, 0.0)), false);

    let seen = convert_marker(&settings, ViewDirection::STRAIGHT_AHEAD, false);

    assert_direction(-15.0, 0.0, seen);
}

#[test]
fn positive_pitch_looks_up_so_content_shifts_down() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("positive_pitch_looks_up_so_content_shifts_down") {
        return;
    }

    let settings = create_settings(None, Some(Rotation::new(0.0, 15.0, 0.0)), false);

    let seen = convert_marker(&settings, ViewDirection::STRAIGHT_AHEAD, false);

    assert_direction(0.0, -15.0, seen);
}

#[test]
fn positive_roll_turns_the_picture_clockwise() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("positive_roll_turns_the_picture_clockwise") {
        return;
    }

    let settings = create_settings(None, Some(Rotation::new(0.0, 0.0, 20.0)), false);

    // A dot 30 degrees straight above the centre. Turning the picture
    // clockwise by 20 degrees carries it to the right, like the hand of a
    // clock moving from 12 towards 1.
    let seen = convert_marker(&settings, ViewDirection::from_longitude_latitude(0.0, 30.0), false);

    let (sin30, cos30) = (0.5, 3.0_f64.sqrt() / 2.0);
    let (sin20, cos20) = ((20.0 * std::f64::consts::PI / 180.0).sin(), (20.0 * std::f64::consts::PI / 180.0).cos());
    let expected = ViewDirection::new(sin30 * sin20, sin30 * cos20, cos30);
    assert!(seen.longitude_degrees() > 5.0, "The dot should have moved to the right.");
    assert_direction(expected.longitude_degrees(), expected.latitude_degrees(), seen);
}

#[test]
fn positive_roll_levels_a_horizon_whose_left_end_is_low() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("positive_roll_levels_a_horizon_whose_left_end_is_low") {
        return;
    }

    // Two points of a tilted horizon: its left end 10 degrees low.
    // tan(tilt) = 10 / 30 for points 30 degrees left of centre, so about 18.4 degrees.
    let tilt_degrees = 10.0_f64.atan2(30.0) * 180.0 / std::f64::consts::PI;
    let settings = create_settings(None, Some(Rotation::new(0.0, 0.0, tilt_degrees)), false);

    let left_end = convert_marker(&settings, ViewDirection::from_longitude_latitude(-30.0, -10.0), false);

    // Not exactly zero because longitude/latitude are not flat x/y, but close.
    assert!((-1.5..=1.5).contains(&left_end.latitude_degrees()), "latitude {}", left_end.latitude_degrees());
    assert!(left_end.longitude_degrees() < -25.0, "longitude {}", left_end.longitude_degrees());
}

#[test]
fn per_eye_offsets_use_the_same_convention() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("per_eye_offsets_use_the_same_convention") {
        return;
    }

    let lens = EyeCalibration { yaw_degrees: 10.0, pitch_degrees: -5.0, ..LEFT_LENS };

    let seen = convert_marker(&create_settings(Some(lens), None, false), ViewDirection::STRAIGHT_AHEAD, false);

    // Yaw first: the dot moves 10 degrees left. Then the head nods down 5
    // degrees about its own axis, which raises everything by 5 degrees.
    assert_direction(-10.0, 5.0, seen);
}

#[test]
fn swap_eyes_puts_the_left_half_of_the_source_in_the_right_half_of_the_output() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "swap_eyes_puts_the_left_half_of_the_source_in_the_right_half_of_the_output",
    ) {
        return;
    }

    let direction = ViewDirection::from_longitude_latitude(-20.0, 10.0);

    let seen_with_swap = convert_marker(&create_settings(None, None, true), direction, true);
    let seen_without_swap = convert_marker(&create_settings(None, None, false), direction, false);

    assert_direction(-20.0, 10.0, seen_with_swap);
    assert_direction(-20.0, 10.0, seen_without_swap);
}

#[test]
fn eye_offset_then_horizon_is_composed_exactly_not_by_adding_angles() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("eye_offset_then_horizon_is_composed_exactly_not_by_adding_angles") {
        return;
    }

    let lens = EyeCalibration { yaw_degrees: 12.0, pitch_degrees: -8.0, roll_degrees: 15.0, ..LEFT_LENS };
    let horizon = Rotation::new(-20.0, 10.0, 25.0);
    let settings = create_settings(Some(lens), Some(horizon), false);

    // Prediction from the definition, with matrices only (no Euler angle
    // extraction): lensDirection = eyeOffset x horizon x outputDirection.
    let output_to_lens = RotationMatrix::from_contract_angles(12.0, -8.0, 15.0).multiply(&RotationMatrix::from_contract(&horizon));

    // What simply adding the angles would predict; it must be visibly
    // different, otherwise this test would prove nothing.
    let naive_output_to_lens = RotationMatrix::from_contract_angles(12.0 - 20.0, -8.0 + 10.0, 15.0 + 25.0);

    let lens_directions = [
        ViewDirection::STRAIGHT_AHEAD,
        ViewDirection::from_longitude_latitude(30.0, 20.0),
        ViewDirection::from_longitude_latitude(-35.0, -25.0),
        ViewDirection::from_longitude_latitude(10.0, -40.0),
    ];

    for lens_direction in lens_directions {
        let expected = output_to_lens.inverse().apply(lens_direction);
        let naive = naive_output_to_lens.inverse().apply(lens_direction);

        let seen = convert_marker(&settings, lens_direction, false);

        assert_direction(expected.longitude_degrees(), expected.latitude_degrees(), seen);
        if lens_direction != ViewDirection::STRAIGHT_AHEAD {
            assert!(
                marker_frames::angle_between_degrees(naive, seen) > 2.0,
                "Adding the angles should give a clearly different (wrong) position for this test to be meaningful."
            );
        }
    }
}

#[test]
fn eye_offset_then_horizon_matches_doing_the_two_rotations_one_after_the_other() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "eye_offset_then_horizon_matches_doing_the_two_rotations_one_after_the_other",
    ) {
        return;
    }

    let lens = EyeCalibration { yaw_degrees: 12.0, pitch_degrees: -8.0, roll_degrees: 15.0, ..LEFT_LENS };
    let horizon = Rotation::new(-20.0, 10.0, 25.0);
    let lens_direction = ViewDirection::from_longitude_latitude(-15.0, 20.0);

    // One pass: both rotations combined by the graph builder.
    let combined = convert_marker(&create_settings(Some(lens), Some(horizon), false), lens_direction, false);

    // Two passes with ffmpeg: first only the eye offset, then the horizon
    // rotation applied to the resulting half-equirectangular picture.
    let scratch = ScratchFolder::new("RotationConventionFFmpegTests");
    let input_path = scratch.path_text_of("dual-fisheye.gray");
    let output_path = scratch.path_text_of("two-pass.gray");
    std::fs::write(&input_path, marker_frames::draw_fisheye_marker(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, &lens, lens_direction))
        .unwrap();

    let eye_only_graph = filter_graph_builder::build(
        &marker_frames::create_source(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, "gray", 8, None),
        &create_settings(Some(lens), None, false),
        FilterGraphPurpose::EXPORT,
        None,
        false,
    )
    .unwrap();
    let horizon_only = V360Rotation::from_matrix(&RotationMatrix::from_contract(&horizon));
    let second_pass = format!(
        "[vout]crop=w={EYE_SIZE_PIXELS}:h={EYE_SIZE_PIXELS}:x=0:y=0,v360=input=hequirect:output=hequirect:interp=lanczos:yaw={}:pitch={}:roll={}:rorder=ypr,pad=w={}:h={EYE_SIZE_PIXELS}[twopass]",
        dotnet_text::format_double_custom(horizon_only.yaw_degrees, 6),
        dotnet_text::format_double_custom(horizon_only.pitch_degrees, 6),
        dotnet_text::format_double_custom(horizon_only.roll_degrees, 6),
        2 * EYE_SIZE_PIXELS
    );

    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        &marker_frames::size_text(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS),
        "-i",
        &input_path,
        "-filter_complex",
        &format!("{eye_only_graph};{second_pass}"),
        "-map",
        "[twopass]",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        &output_path,
    ]);
    let two_passes = marker_frames::measure_marker_direction(&std::fs::read(&output_path).unwrap(), EYE_SIZE_PIXELS, false);

    let difference_degrees = marker_frames::angle_between_degrees(combined, two_passes);
    assert!(difference_degrees < TOLERANCE_DEGREES, "One pass and two passes differ by {difference_degrees:.2} degrees.");
}
