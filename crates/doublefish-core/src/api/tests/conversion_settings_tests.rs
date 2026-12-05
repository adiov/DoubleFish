//! Port of tests/DoubleFish.Core.Tests/Api/ConversionSettingsTests.cs.
//!
//! Tests for the parts of the contract that are plain arithmetic and need no FFmpeg: default
//! settings from a preset, and validation.

use crate::api::{
    AudioMode, ColorTransformKind, ConversionSettings, EncoderOptions, ExportRequest, EyeCalibration, EyeCircle, EyeCircles,
    LensPreset, MediaInfo, NormalizedEyeCircle, ProblemSeverity, Rational, Rotation, TrimRange, VideoCodec,
};
use crate::support::test_support::assert_equal_precision;
use crate::TimeSpan;

fn create_source() -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\example.mp4".to_string(),
        width: 8192,
        height: 4096,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: true,
        audio_codec: Some("aac".to_string()),
        ..MediaInfo::default()
    }
}

fn create_preset() -> LensPreset {
    LensPreset {
        id: "test-190".to_string(),
        name: "Test lens, 190 degrees".to_string(),
        fov_degrees: 190.0,
        left_circle: NormalizedEyeCircle::new(0.25, 0.5, 0.23),
        right_circle: NormalizedEyeCircle::new(0.75, 0.5, 0.23),
        ..LensPreset::default()
    }
}

#[test]
fn create_default_scales_preset_circles_to_the_frame() {
    let settings = ConversionSettings::create_default(&create_source(), &create_preset());

    assert_equal_precision(2048.0, settings.left_eye.center_x_pixels, 6);
    assert_equal_precision(2048.0, settings.left_eye.center_y_pixels, 6);
    assert_equal_precision(6144.0, settings.right_eye.center_x_pixels, 6);
    assert_equal_precision(0.23 * 8192.0, settings.left_eye.radius_pixels, 6);
    assert_eq!(190.0, settings.right_eye.fov_degrees);
    assert!(settings.swap_eyes);
    assert!(settings.horizon.is_none());
    assert!(settings.trim.is_whole_clip());
    assert_eq!(ColorTransformKind::None, settings.color.kind);
}

#[test]
fn create_default_proposes_an_output_size_that_matches_source_detail() {
    let settings = ConversionSettings::create_default(&create_source(), &create_preset());

    // Diameter 2 x 0.23 x 8192 = 3768.32 px covers 190 degrees, so 180
    // degrees span 3569.99 px, which rounds to 3568 (a multiple of 16).
    assert_eq!(3568, settings.output_eye_size_pixels);
    assert_eq!(7136, settings.output_width_pixels());
    assert_eq!(3568, settings.output_height_pixels());
    assert!(settings.validate(Some(&create_source())).is_empty());
}

#[test]
fn validate_reports_each_bad_value_with_its_field() {
    let settings = ConversionSettings {
        output_eye_size_pixels: 1001,
        horizon: Rotation::new(0.0, 120.0, 0.0),
        trim: TrimRange::new(Some(TimeSpan::from_seconds(5.0)), Some(TimeSpan::from_seconds(2.0))),
        ..ConversionSettings::create_default(&create_source(), &create_preset())
    };

    let problems = settings.validate(Some(&create_source()));

    assert!(problems.iter().any(|problem| problem.is_error() && problem.field == "OutputEyeSizePixels"));
    assert!(problems.iter().any(|problem| problem.is_error() && problem.field == "Horizon.PitchDegrees"));
    assert!(problems.iter().any(|problem| problem.is_error() && problem.field == "Trim.Out"));
    assert!(!settings.is_valid(Some(&create_source())));
}

#[test]
fn validate_rejects_absurd_circle_numbers_with_or_without_a_clip() {
    // Regression: a radius of 1e12 passed validation and then overflowed
    // the pixel arithmetic of the filter graph (OverflowException).
    for (radius, center_x, center_y, expected_field) in [
        (1e12, 2048.0, 2048.0, "LeftEye.RadiusPixels"),
        (1500.0, 1e12, 2048.0, "LeftEye.CenterXPixels"),
        (1500.0, 2048.0, -1e300, "LeftEye.CenterXPixels"),
        (f64::INFINITY, 2048.0, 2048.0, "LeftEye.RadiusPixels"),
    ] {
        let mut settings = ConversionSettings::create_default(&create_source(), &create_preset());
        settings.left_eye =
            EyeCalibration { radius_pixels: radius, center_x_pixels: center_x, center_y_pixels: center_y, ..settings.left_eye };

        assert!(settings.validate(None).iter().any(|problem| problem.is_error() && problem.field == expected_field));
        assert!(settings
            .validate(Some(&create_source()))
            .iter()
            .any(|problem| problem.is_error() && problem.field == expected_field));
    }
}

#[test]
fn with_circle_centers_moves_the_circles_but_keeps_radius_field_of_view_and_offsets() {
    let mut original = ConversionSettings::create_default(&create_source(), &create_preset());
    original.left_eye.yaw_degrees = 0.5;
    let detected = EyeCircles::new(EyeCircle::new(2000.0, 2100.0, 1999.0), EyeCircle::new(6100.0, 2010.0, 1998.0));

    let moved = original.with_circle_centers(&detected);

    assert_eq!(2000.0, moved.left_eye.center_x_pixels);
    assert_eq!(2100.0, moved.left_eye.center_y_pixels);
    assert_eq!(6100.0, moved.right_eye.center_x_pixels);
    assert_eq!(2010.0, moved.right_eye.center_y_pixels);
    assert_eq!(original.left_eye.radius_pixels, moved.left_eye.radius_pixels);
    assert_eq!(original.right_eye.radius_pixels, moved.right_eye.radius_pixels);
    assert_eq!(original.left_eye.fov_degrees, moved.left_eye.fov_degrees);
    assert_eq!(0.5, moved.left_eye.yaw_degrees);
}

#[test]
fn export_request_output_path_that_is_not_a_path_is_a_problem_not_an_exception() {
    // Regression: a NUL character made Validate() throw ArgumentException.
    let settings = ConversionSettings::create_default(&create_source(), &create_preset());
    let request = ExportRequest::new(r"C:\clips\example.mp4", "C:\\out\\bad\0name.mp4", settings, EncoderOptions::default());

    let problems = request.validate(None);

    assert!(problems
        .iter()
        .any(|problem| problem.is_error() && problem.field == "OutputPath" && problem.message.contains("not a valid path")));
}

#[test]
fn validate_warns_when_a_circle_is_in_the_wrong_half() {
    let original = ConversionSettings::create_default(&create_source(), &create_preset());
    let swapped_by_mistake = ConversionSettings { left_eye: original.right_eye, right_eye: original.left_eye, ..original };

    let problems = swapped_by_mistake.validate(Some(&create_source()));

    assert_eq!(2, problems.len());
    for problem in &problems {
        assert_eq!(ProblemSeverity::Warning, problem.severity);
    }

    assert!(swapped_by_mistake.is_valid(Some(&create_source())));
}

#[test]
fn encoder_defaults_follow_the_source() {
    let options = EncoderOptions::create_default(&create_source());

    assert_eq!(VideoCodec::H265, options.codec);
    assert_eq!(10, options.bit_depth);
    assert_eq!(AudioMode::Copy, options.audio);
    assert!(options.inject_vr180_metadata);
    assert!(options.validate().is_empty());
}

#[test]
fn rational_parses_ffprobe_frame_rates() {
    let rate = Rational::try_parse("30000/1001").expect("a frame rate");
    assert_eq!(Rational::new(30000, 1001), rate);
    assert_equal_precision(29.97, rate.to_double(), 2);
    assert!(Rational::try_parse("abc").is_none());
}
