//! Port of tests/DoubleFish.Core.Tests/Cli/CommandLineTests.cs: the command-line converter's
//! argument handling, checked without running FFmpeg.

use std::io::Write;
use std::sync::{Arc, Mutex};

use doublefish_core::api::{BuiltInColorTransform, ColorTransformKind, ExportProgress, ExportStage, Rotation};
use doublefish_core::lenses::lens_presets;
use doublefish_core::{CancellationToken, TimeSpan};

use super::test_support::usage_message;
use crate::command_line::{value_parsers, ParsedArguments};
use crate::commands::console_progress_line::ConsoleProgressLine;
use crate::commands::{conversion_options, describe};
use crate::console::NEW_LINE;
use crate::{exit_codes, program};

const VALUE_OPTIONS: [&str; 2] = ["--horizon", "--time"];
const FLAGS: [&str; 1] = ["--no-swap"];

#[test]
fn parse_separates_positionals_values_and_flags() {
    let parsed = ParsedArguments::parse(
        &["in.mp4", "--horizon", "-5,0,2", "--no-swap", "out.mp4", "--time=1.5"],
        &VALUE_OPTIONS,
        &FLAGS,
        &[],
    )
    .unwrap();

    assert_eq!(["in.mp4", "out.mp4"], parsed.positionals());
    assert_eq!(Some("-5,0,2"), parsed.get_value("--horizon")); // a value may start with a dash
    assert_eq!(Some("1.5"), parsed.get_value("--time"));
    assert!(parsed.has_flag("--no-swap"));
    assert_eq!(None, parsed.get_value("--missing"));
}

#[test]
fn parse_rejects_what_it_does_not_understand() {
    for bad_argument in [
        "--bogus",       // unknown option
        "--time",        // value missing
        "--no-swap=yes", // flag with a value
    ] {
        let result = ParsedArguments::parse(&["in.mp4", bad_argument], &VALUE_OPTIONS, &FLAGS, &[]);
        assert!(result.is_err_and(|error| error.is_usage()), "{bad_argument}");
    }
}

#[test]
fn parse_rejects_a_repeated_option() {
    let result = ParsedArguments::parse(&["--time", "1", "--time", "2"], &VALUE_OPTIONS, &FLAGS, &[]);
    assert!(result.is_err_and(|error| error.is_usage()));
}

#[test]
fn require_positionals_names_the_missing_argument() {
    let parsed = ParsedArguments::parse(&["in.mp4"], &VALUE_OPTIONS, &FLAGS, &[]).unwrap();

    let message = usage_message(parsed.require_positionals(&["input clip", "output file"]));

    assert!(message.contains("output file"), "{message}");
}

#[test]
fn parse_time_accepts_seconds_and_clock_notation() {
    for (text, expected_seconds) in [("12.5", 12.5), ("1:02.5", 62.5), ("1:00:01", 3601.0)] {
        let seconds = value_parsers::parse_time("--in", text).unwrap().total_seconds();
        // `Assert.Equal(expected, actual, precision: 6)`.
        assert!((expected_seconds - seconds).abs() < 0.5e-6, "{text}: {seconds}");
    }
}

#[test]
fn parse_time_rejects_everything_else() {
    for text in ["-1", "abc", "1:2:3:4", "1,5"] {
        assert!(value_parsers::parse_time("--in", text).is_err_and(|error| error.is_usage()), "{text}");
    }
}

/// The C# sets the thread's culture to German first; Rust has no ambient culture, so the test
/// keeps what it is about: a decimal point is read and written.
#[test]
fn numbers_use_a_decimal_point_whatever_the_users_regional_settings() {
    let rotation = value_parsers::parse_rotation("--horizon", "1.5,-2.25,0").unwrap();

    assert_eq!(Rotation::new(1.5, -2.25, 0.0), rotation);
    assert_eq!("1.5", describe::number2(1.5));
}

#[test]
fn parse_color_knows_the_built_in_names() {
    for (text, expected_kind, expected_built_in) in [
        ("none", ColorTransformKind::None, BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        ("clog", ColorTransformKind::BuiltIn, BuiltInColorTransform::CanonLogRec709ToRec709),
        ("clog2", ColorTransformKind::BuiltIn, BuiltInColorTransform::CanonLog2CinemaGamutToRec709),
        ("CLOG3", ColorTransformKind::BuiltIn, BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        ("clog3-bt709-assist", ColorTransformKind::BuiltIn, BuiltInColorTransform::CanonLog3Rec709ViewAssist),
        ("clog3-bt2020-assist", ColorTransformKind::BuiltIn, BuiltInColorTransform::CanonLog3Rec2020ViewAssist),
    ] {
        let color = value_parsers::parse_color("--color", text).unwrap();

        assert_eq!(expected_kind, color.kind, "{text}");
        assert_eq!(expected_built_in, color.built_in, "{text}");
    }
}

#[test]
fn parse_color_treats_a_cube_file_name_as_a_custom_lut_and_rejects_other_text() {
    let color = value_parsers::parse_color("--color", "look.cube").unwrap();

    assert_eq!(ColorTransformKind::CustomCubeLut, color.kind);
    // `Path.IsPathFullyQualified`.
    assert!(std::path::Path::new(color.custom_cube_lut_path.as_deref().unwrap()).is_absolute());
    assert!(value_parsers::parse_color("--color", "vivid").is_err_and(|error| error.is_usage()));
}

#[test]
fn find_preset_defaults_to_the_first_preset_and_rejects_unknown_ids() {
    assert!(std::ptr::eq(&lens_presets::all()[0], conversion_options::find_preset(None).unwrap()));
    assert_eq!(
        lens_presets::RF_S_39MM_ID,
        conversion_options::find_preset(Some(&lens_presets::RF_S_39MM_ID.to_uppercase())).unwrap().id
    );
    assert!(conversion_options::find_preset(Some("no-such-lens")).is_err_and(|error| error.is_usage()));
}

/// A `StringWriter` the test can read after the progress line took ownership of the writer.
#[derive(Clone, Default)]
struct SharedText(Arc<Mutex<Vec<u8>>>);

impl Write for SharedText {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl SharedText {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

#[test]
fn progress_line_when_redirected_writes_whole_lines_and_always_the_final_one() {
    let writer = SharedText::default();
    let line = ConsoleProgressLine::new(Box::new(writer.clone()), false);

    line.report(&progress(ExportStage::Encoding, 0.10, 0.0));
    line.report(&progress(ExportStage::Encoding, 0.20, 0.2)); // too soon: skipped
    line.report(&progress(ExportStage::Encoding, 0.60, 1.5));
    line.report(&progress(ExportStage::Done, 1.0, 1.6));

    let text = writer.text();
    let lines: Vec<&str> = text.split(NEW_LINE).filter(|line| !line.is_empty()).collect();
    assert_eq!(3, lines.len(), "{text}");
    assert!(lines[0].starts_with("Encoding  10.0%"), "{}", lines[0]);
    assert!(lines[1].starts_with("Encoding  60.0%"), "{}", lines[1]);
    assert!(lines[2].starts_with("Done 100.0%"), "{}", lines[2]);
}

#[test]
fn unknown_command_is_a_usage_error() {
    assert_eq!(exit_codes::USAGE_ERROR, program::main_with_token(&["frobnicate"], &CancellationToken::none()));
}

fn progress(stage: ExportStage, fraction: f64, elapsed_seconds: f64) -> ExportProgress {
    let mut progress = ExportProgress::default();
    progress.stage = stage;
    progress.fraction = fraction;
    progress.frames_done = (fraction * 60.0) as i64;
    progress.total_frames = 60;
    progress.fps = 30.0;
    progress.elapsed = TimeSpan::from_seconds(elapsed_seconds);
    progress
}
