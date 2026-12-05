//! Port of tests/DoubleFish.Core.Tests/FFmpeg/ExportStartTimecodeTests.cs.
//!
//! Which frame an export starts on in each projection mode, the timecode that follows from it,
//! and the options that write it, without running FFmpeg. The first-frame values for fast
//! projection are FFmpeg 7.1.1's own behaviour, measured on clips whose frames carry their number
//! (`timecode_end_to_end_tests` repeats the measurement); the timecodes are worked out by hand.

use crate::api::{AudioMode, ColorTransform, ConversionSettings, EncoderOptions, MediaInfo, Rational, Timecode, TrimRange, VideoCodec};
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::precise_export_command_builder::{self, EncoderArgumentOptions};
use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
use crate::ffmpeg::precise_frame_window::PreciseFrameWindow;
use crate::ffmpeg::{export_command_builder, export_start_timecode};
use crate::lenses::lens_presets;
use crate::TimeSpan;

const FPS_23976: Rational = Rational::new(24000, 1001);
const FPS_25: Rational = Rational::new(25, 1);
const FPS_2997: Rational = Rational::new(30000, 1001);
const NO_TIME_BASE: Rational = Rational::new(0, 0);

/// Start timecode of the real sample clip this feature was specified on.
const SAMPLE_START: &str = "00:48:50;01";

fn clip_with(frame_rate: Rational, start_timecode: Option<&str>, time_base: Rational, video_start_seconds: f64, has_audio: bool) -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\clip.mp4".to_string(),
        width: 3840,
        height: 2160,
        frame_rate,
        duration: TimeSpan::from_seconds(30.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        has_audio,
        audio_codec: has_audio.then(|| "aac".to_string()),
        start_timecode: start_timecode.and_then(Timecode::try_parse),
        video_time_base: time_base,
        video_start_time: TimeSpan::from_seconds(video_start_seconds),
        ..MediaInfo::default()
    }
}

fn clip(frame_rate: Rational, start_timecode: Option<&str>, time_base: Rational) -> MediaInfo {
    clip_with(frame_rate, start_timecode, time_base, 0.0, true)
}

fn trim_from(seconds: f64) -> TrimRange {
    TrimRange::new(Some(TimeSpan::from_seconds(seconds)), None)
}

fn window(frame_rate: Rational, trim: &TrimRange) -> PreciseFrameWindow {
    PreciseFrameWindow::create(frame_rate, trim, NO_TIME_BASE, TimeSpan::ZERO).unwrap()
}

fn fast_first_frame(clip: &MediaInfo, trim_in_seconds: f64) -> i64 {
    export_start_timecode::get_fast_first_frame_index(clip, &trim_from(trim_in_seconds))
}

fn precise_first_frame(clip: &MediaInfo, trim: &TrimRange) -> i64 {
    export_start_timecode::get_precise_first_frame_index(clip, &window(clip.frame_rate, trim))
}

fn text(timecode: Option<Timecode>) -> Option<String> {
    timecode.map(|timecode| timecode.to_string())
}

// ---- the first frame of a fast export (FFmpeg's -ss rule) --------------------

#[test]
fn fast_at_2997_starts_on_the_first_frame_at_or_after_the_trim_start() {
    for (trim_in_seconds, expected_frame) in [
        (1.001, 30),    // exactly on frame 30
        (1.0, 30),      // between frames 29 and 30: the next one
        (5.0, 150),
        (9.943267, 298), // frame 298 is at 9.9432667 s; the typed value is 0.3 microseconds late
        (9.976633, 299),
        (1.3347, 41), // 0.001 frames after frame 40: too late for it
        (0.0333, 1),
        (20.02, 600),
    ] {
        assert_eq!(
            expected_frame,
            fast_first_frame(&clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000)), trim_in_seconds),
            "{trim_in_seconds}"
        );
    }
}

#[test]
fn fast_rounds_the_trim_start_to_the_clips_time_unit_as_ffmpeg_does() {
    for (trim_in_seconds, expected_frame) in [
        (1.334667, 32), // frame 32 is at tick 32032 of 1/24000 s
        (1.334680, 32), // 0.3 ticks late: FFmpeg rounds the trim start to the tick, frame 32 is kept
        (1.334690, 33), // 0.6 ticks late: rounds to the next tick, frame 32 is gone
        (1.3, 32),
        (2.0019, 48),
        (2.0021, 49),
    ] {
        assert_eq!(
            expected_frame,
            fast_first_frame(&clip(FPS_23976, None, Rational::new(1, 24000)), trim_in_seconds),
            "{trim_in_seconds}"
        );
    }
}

#[test]
fn fast_at_25_with_ffmpegs_mp4_time_unit() {
    for (trim_in_seconds, expected_frame) in [
        (1.0, 25),
        (1.000030, 25), // 0.38 ticks of 1/12800 s late
        (1.000045, 26), // 0.58 ticks late
        (0.52, 13),
        (1.3, 33),
    ] {
        assert_eq!(expected_frame, fast_first_frame(&clip(FPS_25, None, Rational::new(1, 12800)), trim_in_seconds), "{trim_in_seconds}");
    }
}

#[test]
fn fast_with_a_coarse_time_unit_uses_the_rounded_time_stamps_of_the_frames() {
    // Matroska counts in milliseconds: frame 1 of a 29.97 fps clip (33.367 ms) is stored as 33 ms.
    let clip = clip(FPS_2997, None, Rational::new(1, 1000));

    assert_eq!(1, fast_first_frame(&clip, 0.033)); // tick 33 >= tick 33
    assert_eq!(1, fast_first_frame(&clip, 0.0334)); // rounds to tick 33
    assert_eq!(2, fast_first_frame(&clip, 0.0336)); // rounds to tick 34
}

#[test]
fn fast_when_the_time_unit_is_one_frame_rounds_an_exact_half_unit_up_as_ffmpeg_does() {
    for (trim_in_seconds, expected_frame) in [
        (0.650650, 20), // exactly 19.5 units: FFmpeg rounds the half up (floating point said 19)
        (0.050050, 2),  // exactly 1.5 units
        (0.016683, 0),  // 0.49999 units: rounds down, frame 0 is kept
        (0.083417, 3),  // 2.50001 units
        (0.633967, 19), // frame 19's own time
    ] {
        assert_eq!(
            expected_frame,
            fast_first_frame(&clip(FPS_2997, Some(SAMPLE_START), Rational::new(1001, 30000)), trim_in_seconds),
            "{trim_in_seconds}"
        );
    }
}

#[test]
fn fast_far_into_a_long_clip_still_counts_exactly() {
    // Ten hours in: frame 1 080 000 of a 29.97 fps clip is at exactly 36 036 s (1 080 000 x 1001 / 30000).
    let clip = clip(FPS_2997, Some("00:00:00;00"), Rational::new(1001, 30000));

    assert_eq!(1_080_000, fast_first_frame(&clip, 36036.0));
    assert_eq!(1_080_000, fast_first_frame(&clip, 36036.016683)); // 0.49999 units later: rounds back
    assert_eq!(1_080_001, fast_first_frame(&clip, 36036.016684)); // 0.50002 units later: rounds on
}

#[test]
fn fast_without_a_known_time_unit_counts_in_microseconds() {
    let clip = clip(FPS_2997, Some(SAMPLE_START), NO_TIME_BASE);

    assert_eq!(30, fast_first_frame(&clip, 1.001));
    assert_eq!(150, fast_first_frame(&clip, 5.0));
}

#[test]
fn without_a_trim_start_both_modes_start_on_frame_zero() {
    let clip = clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000));

    for trim in [
        TrimRange::WHOLE_CLIP,
        TrimRange::new(None, Some(TimeSpan::from_seconds(2.0))),
        TrimRange::new(Some(TimeSpan::ZERO), None),
    ] {
        assert_eq!(0, export_start_timecode::get_fast_first_frame_index(&clip, &trim));
        assert_eq!(0, precise_first_frame(&clip, &trim));
    }
}

#[test]
fn precise_starts_on_the_frame_its_window_chose() {
    for (trim_in_seconds, expected_frame) in [(1.001, 30), (1.0, 30), (5.0, 150), (9.943267, 298), (9.976633, 299)] {
        let clip = clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000));
        let window = window(clip.frame_rate, &trim_from(trim_in_seconds));

        assert_eq!(expected_frame, window.first_frame_index, "{trim_in_seconds}");
        assert_eq!(window.first_frame_index, export_start_timecode::get_precise_first_frame_index(&clip, &window));
    }
}

// ---- a picture that starts later than the file -------------------------------

#[test]
fn late_picture_fast_counts_frames_from_the_first_picture() {
    // 25 fps picture that starts 0.52 s (13 frame durations) after the sound.
    let clip = clip_with(FPS_25, Some("01:00:00:00"), Rational::new(1, 12800), 0.52, true);

    assert_eq!(0, fast_first_frame(&clip, 0.3)); // before the picture: its first frame is the first written
    assert_eq!(0, fast_first_frame(&clip, 0.52));
    assert_eq!(2, fast_first_frame(&clip, 0.6)); // 0.08 s into the picture
    assert_eq!(12, fast_first_frame(&clip, 1.0));
}

#[test]
fn late_picture_precise_counts_back_over_the_repeats_of_the_first_picture() {
    let clip = clip_with(FPS_25, Some("01:00:00:00"), Rational::new(1, 12800), 0.52, true);

    // Untrimmed, 13 repeats of the first picture come before it.
    assert_eq!(-13, precise_first_frame(&clip, &TrimRange::WHOLE_CLIP));
    assert_eq!(
        Some("00:59:59:12".to_string()),
        text(export_start_timecode::for_precise_export(&clip, &PreciseFrameWindow::WHOLE_CLIP))
    );

    // From 0.6 s the output starts on slot 15, which shows picture 2: the same as the fast export.
    assert_eq!(2, precise_first_frame(&clip, &trim_from(0.6)));
    assert_eq!(Some("01:00:00:02".to_string()), text(export_start_timecode::for_fast_export(&clip, &trim_from(0.6))));
    assert_eq!(Some("01:00:00:00".to_string()), text(export_start_timecode::for_fast_export(&clip, &TrimRange::WHOLE_CLIP)));
}

// ---- the timecode of the export ------------------------------------------------

#[test]
fn both_modes_give_the_sample_clip_the_timecode_of_its_first_frame() {
    for (trim_in_seconds, expected) in [
        (None, "00:48:50;01"),
        (Some(1.001), "00:48:51;01"), // the agreed case: 30 frames in
        (Some(5.0), "00:48:55;01"),
        (Some(9.943267), "00:48:59;29"),
        (Some(9.976633), "00:49:00;02"), // across the minute: ;00 and ;01 do not exist
        (Some(10.5), "00:49:00;18"),
        (Some(20.02), "00:49:10;03"),
    ] {
        let clip = clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000));
        let trim = trim_in_seconds.map_or(TrimRange::WHOLE_CLIP, trim_from);

        assert_eq!(Some(expected.to_string()), text(export_start_timecode::for_fast_export(&clip, &trim)));
        assert_eq!(
            Some(expected.to_string()),
            text(export_start_timecode::for_precise_export(&clip, &window(clip.frame_rate, &trim)))
        );
    }
}

#[test]
fn without_a_source_timecode_there_is_none_to_write() {
    let clip = clip(FPS_2997, None, NO_TIME_BASE);

    assert_eq!(None, export_start_timecode::for_fast_export(&clip, &trim_from(1.001)));
    assert_eq!(None, export_start_timecode::for_precise_export(&clip, &window(clip.frame_rate, &trim_from(1.001))));
}

#[test]
fn a_source_timecode_that_does_not_exist_at_the_clips_rate_is_not_written() {
    // Frame 40 cannot exist at 29.97 fps (a timecode counted at another rate).
    let clip = clip(FPS_2997, Some("00:00:10:40"), NO_TIME_BASE);

    assert_eq!(None, export_start_timecode::for_fast_export(&clip, &TrimRange::WHOLE_CLIP));
    assert_eq!(None, export_start_timecode::for_precise_export(&clip, &PreciseFrameWindow::WHOLE_CLIP));
}

// ---- the options ------------------------------------------------------------------

#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    let index = arguments.iter().position(|argument| argument == option);
    match index {
        Some(index) if index + 1 < arguments.len() => &arguments[index + 1],
        _ => panic!("Option {option} is missing from: {}", arguments.join(" ")),
    }
}

fn contains(arguments: &[String], argument: &str) -> bool {
    arguments.iter().any(|candidate| candidate == argument)
}

#[track_caller]
fn assert_rules_out_a_timecode(arguments: &[String]) {
    assert!(!contains(arguments, "-timecode"));
    assert_eq!("timecode=", value_after(arguments, "-metadata"));
    assert_eq!("0", value_after(arguments, "-write_tmcd"));
}

const DEFAULT_OUTPUT: &str = r"D:\out\clip.mp4";

fn settings(clip: &MediaInfo, trim: &TrimRange) -> ConversionSettings {
    ConversionSettings { output_eye_size_pixels: 256, trim: *trim, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) }
}

fn fast_arguments(clip: &MediaInfo, trim: &TrimRange, encoder: Option<EncoderOptions>, output: &str) -> Vec<String> {
    export_command_builder::build_for(EncoderPlatform::Nvidia, clip, &settings(clip, trim), &encoder.unwrap_or_default(), "[0:v]scale=512:256[vout]", output).unwrap()
}

fn precise_arguments(clip: &MediaInfo, trim: &TrimRange, encoder: Option<EncoderOptions>, output: &str) -> Vec<String> {
    precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, clip,
        &settings(clip, trim),
        &encoder.unwrap_or_default(),
        PreciseFrameFormat::for_export(clip, &ColorTransform::none()),
        &window(clip.frame_rate, trim),
        output,
        &EncoderArgumentOptions::default(),
    )
    .unwrap()
}

#[test]
fn add_arguments_writes_the_timecode_or_rules_it_out() {
    let mut with_timecode = Vec::new();
    export_start_timecode::add_arguments(&mut with_timecode, Some(Timecode::new(0, 48, 51, 1, true).unwrap()));
    assert_eq!(vec!["-timecode", "00:48:51;01"], with_timecode);

    let mut without = Vec::new();
    export_start_timecode::add_arguments(&mut without, None);
    assert_eq!(vec!["-metadata", "timecode=", "-write_tmcd", "0"], without);
}

#[test]
fn both_commands_state_the_advanced_timecode_with_and_without_sound() {
    for keeps_sound in [true, false] {
        let clip = clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000));
        let trim = TrimRange::new(Some(TimeSpan::from_seconds(1.001)), Some(TimeSpan::from_seconds(1.068)));
        let encoder =
            EncoderOptions { audio: if keeps_sound { AudioMode::Copy } else { AudioMode::None }, ..EncoderOptions::default() };

        let fast = fast_arguments(&clip, &trim, Some(encoder.clone()), DEFAULT_OUTPUT);
        let precise = precise_arguments(&clip, &trim, Some(encoder), DEFAULT_OUTPUT);

        assert_eq!("00:48:51;01", value_after(&fast, "-timecode"));
        assert_eq!("00:48:51;01", value_after(&precise, "-timecode"));
        assert!(!contains(&fast, "-write_tmcd"));
        assert!(!contains(&precise, "-write_tmcd"));

        // Output options: after the last input, before the output file.
        for arguments in [&fast, &precise] {
            let timecode = arguments.iter().position(|argument| argument == "-timecode").unwrap();
            assert!(timecode > arguments.iter().rposition(|argument| argument == "-i").unwrap());
            assert!(timecode < arguments.len() - 2);
        }
    }
}

#[test]
fn both_commands_state_the_timecode_for_mov_and_pro_res_too() {
    let clip = clip(FPS_2997, Some(SAMPLE_START), Rational::new(1, 30000));
    let pro_res =
        EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::Aac, ..EncoderOptions::default() };

    assert_eq!(
        "00:49:00;02",
        value_after(&fast_arguments(&clip, &trim_from(9.976633), Some(pro_res.clone()), r"D:\out\clip.mov"), "-timecode")
    );
    assert_eq!(
        "00:49:00;02",
        value_after(&precise_arguments(&clip, &trim_from(9.976633), Some(pro_res), r"D:\out\clip.mov"), "-timecode")
    );
}

#[test]
fn both_commands_rule_out_a_timecode_when_the_source_has_none() {
    for has_audio in [true, false] {
        let clip = clip_with(FPS_2997, None, NO_TIME_BASE, 0.0, has_audio);

        assert_rules_out_a_timecode(&fast_arguments(&clip, &trim_from(1.001), None, DEFAULT_OUTPUT));
        assert_rules_out_a_timecode(&precise_arguments(&clip, &trim_from(1.001), None, DEFAULT_OUTPUT));
        assert_rules_out_a_timecode(&fast_arguments(&clip, &TrimRange::WHOLE_CLIP, None, DEFAULT_OUTPUT));
        assert_rules_out_a_timecode(&precise_arguments(&clip, &TrimRange::WHOLE_CLIP, None, DEFAULT_OUTPUT));
    }
}
