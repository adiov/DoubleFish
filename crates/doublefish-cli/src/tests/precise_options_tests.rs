//! Port of tests/DoubleFish.Core.Tests/Cli/PreciseOptionsTests.cs: the command-line options added
//! with lens calibration and precise projection, checked without running FFmpeg, and the settings
//! rule that makes an undecodable clip (camera RAW) fail with a clear message.

use doublefish_core::api::{
    ConversionSettings, EncoderOptions, LensMaskMode, MediaInfo, ProjectionMode, Rational, RawColorSpace,
    RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, SettingsProblem,
};
use doublefish_core::calibration::{calibrated_settings, factory_lens_defaults};
use doublefish_core::lenses::lens_presets;
use doublefish_core::{CancellationToken, TimeSpan};

use super::test_support::{parse_conversion_options as parse, usage_message};
use crate::command_line::value_parsers;
use crate::commands::{conversion_options, describe};
use crate::help_text;

#[test]
fn auto_horizon_alone_has_an_empty_value_and_does_not_swallow_a_file_name() {
    let parsed = parse(&["--auto-horizon", "in.mp4", "out.mp4"]).unwrap();

    assert_eq!(Some(""), parsed.get_value(conversion_options::AUTO_HORIZON));
    assert_eq!(["in.mp4", "out.mp4"], parsed.positionals());
    assert_eq!((true, true), value_parsers::parse_auto_horizon_axes(conversion_options::AUTO_HORIZON, "").unwrap());
}

#[test]
fn auto_horizon_takes_its_axes_in_either_form() {
    let rows: [(&[&str], &str, bool, bool); 4] = [
        (&["in.mp4", "--auto-horizon", "roll"], "roll", false, true),
        (&["in.mp4", "--auto-horizon=tilt"], "tilt", true, false),
        (&["--auto-horizon", "tilt,roll", "in.mp4"], "tilt,roll", true, true),
        (&["--auto-horizon", "Roll,Tilt", "in.mp4"], "Roll,Tilt", true, true),
    ];
    for (arguments, expected_text, level_tilt, level_roll) in rows {
        let parsed = parse(arguments).unwrap();

        assert_eq!(Some(expected_text), parsed.get_value(conversion_options::AUTO_HORIZON));
        assert_eq!(["in.mp4"], parsed.positionals());
        assert_eq!(
            (level_tilt, level_roll),
            value_parsers::parse_auto_horizon_axes(conversion_options::AUTO_HORIZON, expected_text).unwrap()
        );
    }
}

#[test]
fn auto_horizon_rejects_other_attached_values() {
    for argument in ["--auto-horizon=yaw", "--auto-horizon=tilt,tilt", "--auto-horizon="] {
        // An attached empty value is not the same as the option alone, and is not a list of axes.
        assert!(parse(&[argument]).is_err_and(|error| error.is_usage()), "{argument}");
    }
}

#[test]
fn auto_horizon_given_twice_is_an_error() {
    assert!(parse(&["--auto-horizon", "--auto-horizon=roll"]).is_err_and(|error| error.is_usage()));
}

#[test]
fn projection_mask_and_centre_are_parsed() {
    assert_eq!(ProjectionMode::Fast, value_parsers::parse_projection("--projection", "fast").unwrap());
    assert_eq!(ProjectionMode::Precise, value_parsers::parse_projection("--projection", "Precise").unwrap());
    assert!(value_parsers::parse_projection("--projection", "exact").is_err_and(|error| error.is_usage()));

    assert_eq!(LensMaskMode::Automatic, value_parsers::parse_lens_mask("--mask", "auto").unwrap());
    assert_eq!(LensMaskMode::Off, value_parsers::parse_lens_mask("--mask", "off").unwrap());
    assert_eq!(LensMaskMode::Feathered, value_parsers::parse_lens_mask("--mask", "feather").unwrap());
    assert_eq!(LensMaskMode::HardEdge, value_parsers::parse_lens_mask("--mask", "hard").unwrap());
    assert!(value_parsers::parse_lens_mask("--mask", "soft").is_err_and(|error| error.is_usage()));

    assert_eq!((916.71, 1092.7346), value_parsers::parse_center("--left-center", "916.71,1092.7346").unwrap());
    assert!(value_parsers::parse_center("--left-center", "916.71").is_err_and(|error| error.is_usage()));
    assert!(value_parsers::parse_center("--left-center", "1,2,3").is_err_and(|error| error.is_usage()));
}

#[test]
fn help_names_every_new_option() {
    for option in [
        conversion_options::CALIBRATION,
        conversion_options::PROJECTION,
        conversion_options::MASK,
        conversion_options::AUTO_HORIZON,
        conversion_options::LEFT_CENTER,
        conversion_options::RIGHT_CENTER,
    ] {
        assert!(help_text::FULL.contains(option), "{option}");
    }
}

#[test]
fn describe_says_which_projection_and_mask_are_used() {
    let clip = decodable_clip();
    let mut settings = ConversionSettings::create_default(&clip, &lens_presets::all()[0]);
    settings.projection = ProjectionMode::Precise;
    settings.lens_mask = LensMaskMode::Feathered;

    let lines = describe::settings_with_defaults(&settings);

    assert!(lines.iter().any(|line| line.starts_with("projection:") && line.contains("precise")), "{lines:?}");
    assert!(lines.iter().any(|line| line.starts_with("lens mask:") && line.contains("soft edge")), "{lines:?}");
}

// ---- A clip FFmpeg cannot decode ---------------------------------------------------

fn decodable_clip() -> MediaInfo {
    let mut clip = MediaInfo::default();
    clip.path = r"C:\clips\in.mp4".to_string();
    clip.width = 8192;
    clip.height = 4320;
    clip.frame_rate = Rational::new(60000, 1001);
    clip.duration = TimeSpan::from_seconds(17.0);
    clip.video_codec = "hevc".to_string();
    clip.pixel_format = "yuv422p10le".to_string();
    clip.bit_depth = 10;
    clip.has_audio = false;
    clip
}

#[test]
fn cinema_raw_defaults_to_precise_with_optional_development_settings() {
    let mut source = decodable_clip();
    source.path = r"C:\clips\in.CRM".to_string();
    source.video_codec = "craw".to_string();
    source.bit_depth = 12;
    let token = CancellationToken::none();
    let defaults =
        conversion_options::build_settings(&parse(&["--calibration", "preset"]).unwrap(), &source, TimeSpan::ZERO, &token)
            .unwrap();

    assert_eq!(ProjectionMode::Precise, defaults.projection);
    assert_eq!(None, defaults.raw_development);
    assert_eq!(10, EncoderOptions::create_default(&source).bit_depth);

    let adjusted = conversion_options::build_settings(
        &parse(&[
            "--calibration",
            "preset",
            "--raw-space",
            "bt2020",
            "--raw-gamma",
            "pq",
            "--raw-brightness=-0.75",
            "--raw-chromatic-aberration",
            "--raw-peripheral-illumination",
            "--raw-iso",
            "1600",
            "--raw-temperature",
            "4100",
            "--raw-wb-shift=-4",
            "--raw-sharpness",
            "6,5,4",
            "--raw-noise-reduction",
            "2",
        ])
        .unwrap(),
        &source,
        TimeSpan::ZERO,
        &token,
    )
    .unwrap();

    let mut expected = RawDevelopmentSettings::default();
    expected.color_space = RawColorSpace::Bt2020;
    expected.gamma = RawGamma::Pq;
    expected.brightness_stops = -0.75;
    expected.iso_speed = Some(1600);
    expected.white_balance = RawWhiteBalanceMode::Custom;
    expected.color_temperature_kelvin = 4100;
    expected.white_balance_shift = -4.0;
    expected.sharpness_enabled = true;
    expected.sharpness_strength = 6;
    expected.sharpness_fineness = 5;
    expected.sharpness_threshold = 4;
    expected.noise_reduction = 2;
    expected.correct_chromatic_aberration = true;
    expected.correct_peripheral_illumination = true;
    assert_eq!(Some(expected), adjusted.raw_development);
}

#[test]
fn raw_options_on_ordinary_video_are_rejected() {
    let message = usage_message(conversion_options::build_settings(
        &parse(&["--raw-space", "bt709"]).unwrap(),
        &decodable_clip(),
        TimeSpan::ZERO,
        &CancellationToken::none(),
    ));

    assert!(message.contains("Cinema RAW Light"), "{message}");
}

#[test]
fn clip_without_a_pixel_format_cannot_be_converted_and_the_message_says_why() {
    // What the probe reports for a Cinema RAW Light clip: FFmpeg has no decoder for its video.
    let mut raw_clip = decodable_clip();
    raw_clip.video_codec = "unknown".to_string();
    raw_clip.pixel_format = String::new();
    raw_clip.bit_depth = 8;
    let settings = ConversionSettings::create_default(&raw_clip, &lens_presets::all()[0]);

    let problem = single_error(&settings.validate(Some(&raw_clip)));

    assert_eq!(ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD, problem.field);
    assert!(problem.message.contains("cannot decode"), "{}", problem.message);
    assert!(problem.message.contains("RAW"), "{}", problem.message);
    assert!(!settings.validate(Some(&decodable_clip())).iter().any(SettingsProblem::is_error));
    assert!(!settings.validate(None).iter().any(SettingsProblem::is_error)); // without a clip there is nothing to say
}

/// `Assert.Single(problems, candidate => candidate.IsError)`.
fn single_error(problems: &[SettingsProblem]) -> SettingsProblem {
    let errors: Vec<&SettingsProblem> = problems.iter().filter(|problem| problem.is_error()).collect();
    assert_eq!(1, errors.len(), "{problems:?}");
    errors[0].clone()
}

// ---- Options that do not fit a lens calibration ----------------------------------------

fn calibrated_settings_for(clip: &MediaInfo, projection: ProjectionMode) -> ConversionSettings {
    let model = factory_lens_defaults::create_model(
        factory_lens_defaults::rf_s_39mm_dual_fisheye(),
        clip.width,
        clip.height,
        None,
        None,
    )
    .unwrap();
    calibrated_settings::create(clip, &model, projection).unwrap()
}

#[test]
fn auto_circles_is_refused_with_a_lens_calibration_and_the_message_names_both_ways_out() {
    // The detected radius is the edge of the lit area; paired with the calibration's field of
    // view it magnified the fast projection by about 10 % without a word.
    let clip = decodable_clip();
    let calibrated = calibrated_settings_for(&clip, ProjectionMode::Fast);

    let refusal = usage_message(conversion_options::refuse_detected_circle_size_with_lens_calibration(&calibrated));

    assert!(refusal.contains(conversion_options::AUTO_CENTERS), "{refusal}");
    assert!(refusal.contains(&format!("{} preset", conversion_options::CALIBRATION)), "{refusal}");

    // With a preset the option keeps working as it always did.
    conversion_options::refuse_detected_circle_size_with_lens_calibration(&ConversionSettings::create_default(
        &clip,
        &lens_presets::all()[0],
    ))
    .unwrap();
}

#[test]
fn in_precise_projection_an_ignored_radius_or_field_of_view_does_not_change_the_output_size() {
    let clip = decodable_clip();
    let precise = calibrated_settings_for(&clip, ProjectionMode::Precise);
    let proposed_size = precise.output_eye_size_pixels;

    // What '--fov 150' does to the settings: precise projection ignores it (and warns).
    let mut edited = precise.clone();
    edited.left_eye.fov_degrees = 150.0;
    edited.right_eye.fov_degrees = 150.0;
    assert_ne!(proposed_size, ConversionSettings::recommend_output_eye_size_pixels(&edited.left_eye, &edited.right_eye));

    assert_eq!(proposed_size, conversion_options::choose_output_eye_size_pixels(&edited, proposed_size, None, true));

    // In fast projection the field of view is used, so the size follows it; and --eye-size always wins.
    let mut fast = edited.clone();
    fast.projection = ProjectionMode::Fast;
    assert_eq!(
        ConversionSettings::recommend_output_eye_size_pixels(&fast.left_eye, &fast.right_eye),
        conversion_options::choose_output_eye_size_pixels(&fast, proposed_size, None, true)
    );
    assert_eq!(proposed_size, conversion_options::choose_output_eye_size_pixels(&fast, proposed_size, None, false));
    assert_eq!(1024, conversion_options::choose_output_eye_size_pixels(&edited, proposed_size, Some(1024), true));
}

#[test]
fn help_does_not_offer_auto_circles_without_saying_it_needs_a_preset() {
    assert!(!help_text::FULL.contains("out.mp4 --auto-circles"));
    assert!(help_text::FULL.contains("--calibration preset --auto-circles"));
}

// ---- What precise projection needs from the clip ---------------------------------------

#[test]
fn precise_projection_of_a_clip_without_a_frame_rate_is_a_settings_error_not_an_exception_from_the_export() {
    let mut clip = decodable_clip();
    clip.frame_rate = Rational::new(0, 1);
    let precise = calibrated_settings_for(&clip, ProjectionMode::Precise);

    let problem = single_error(&precise.validate(Some(&clip)));

    assert_eq!("Projection", problem.field);
    assert!(problem.message.contains("frame rate"), "{}", problem.message);
    assert!(problem.message.contains("fast projection"), "{}", problem.message);

    // Fast projection keeps the clip's own time stamps and does not need the rate.
    let mut fast = precise.clone();
    fast.projection = ProjectionMode::Fast;
    assert!(!fast.validate(Some(&clip)).iter().any(SettingsProblem::is_error));
}

#[test]
fn precise_projection_of_a_frame_too_large_for_the_remap_engine_is_a_settings_error() {
    for (width, height) in [
        (32768, 16384), // a side beyond what a remap map can address
        (32000, 16000), // each side addressable, but 3 GB as 16-bit planes
    ] {
        let mut clip = decodable_clip();
        clip.width = width;
        clip.height = height;
        let precise = calibrated_settings_for(&clip, ProjectionMode::Precise);

        assert!(
            precise
                .validate(Some(&clip))
                .iter()
                .any(|problem| problem.is_error() && problem.field == "Projection" && problem.message.contains("too large")),
            "{width} x {height}"
        );
        let mut fast = precise.clone();
        fast.projection = ProjectionMode::Fast;
        assert!(!fast.validate(Some(&clip)).iter().any(|problem| problem.field == "Projection"), "{width} x {height}");
    }
}
