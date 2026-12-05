//! Port of tests/DoubleFish.Core.Tests/Timing/TimecodeTests.cs.
//!
//! Timecode reading, writing and counting. The expected values are worked out by hand from the
//! SMPTE rule (or by `labels_in_order`, which simply walks through the labels the slow way),
//! never by the code under test.

use crate::api::{Error, Rational, Timecode};
use crate::timing::TimecodeCounting;

const FPS_23976: Rational = Rational::new(24000, 1001);
const FPS_24: Rational = Rational::new(24, 1);
const FPS_25: Rational = Rational::new(25, 1);
const FPS_2997: Rational = Rational::new(30000, 1001);
const FPS_5994: Rational = Rational::new(60000, 1001);
const FPS_11988: Rational = Rational::new(120000, 1001);

fn parse(text: &str) -> Timecode {
    Timecode::try_parse(text).unwrap_or_else(|| panic!("'{text}' was not read as a timecode."))
}

/// The timecode N frames after `start`, as text; "none" when it cannot be counted.
fn advance(start: &str, frames: i64, frame_rate: Rational) -> String {
    parse(start).advanced_by(frames, frame_rate).map_or_else(|| "none".to_string(), |timecode| timecode.to_string())
}

fn rate_for_code(rate_code: i32) -> Rational {
    match rate_code {
        2997 => FPS_2997,
        5994 => FPS_5994,
        23976 => FPS_23976,
        _ => FPS_25,
    }
}

// ---- reading and writing ----------------------------------------------

#[test]
fn reads_the_forms_cameras_and_ffmpeg_write() {
    for (text, hours, minutes, seconds, frames, is_drop_frame) in [
        ("00:48:50;01", 0, 48, 50, 1, true),
        ("00:48:50:01", 0, 48, 50, 1, false),
        ("00:48:50.01", 0, 48, 50, 1, true), // FFmpeg also writes drop-frame with a full stop
        ("23:59:59:29", 23, 59, 59, 29, false),
        ("  01:02:03:04\n", 1, 2, 3, 4, false),
        ("00:00:59;119", 0, 0, 59, 119, true), // 119.88 fps needs three digits
    ] {
        let timecode = parse(text);

        assert_eq!(
            (hours, minutes, seconds, frames, is_drop_frame),
            (timecode.hours(), timecode.minutes(), timecode.seconds(), timecode.frames(), timecode.is_drop_frame())
        );
    }
}

/// The C# row `null` has no counterpart: the text is not optional here.
#[test]
fn refuses_anything_else() {
    for text in [
        "",
        "   ",
        "garbage",
        "00:48:50",      // no frames
        "0:48:50:01",    // one-digit hours
        "00:48:50:1",    // one-digit frames
        "00:48:50:0001", // four-digit frames
        "24:00:00:00",   // hours over 23
        "00:60:00:00",   // minutes over 59
        "00:00:60:00",   // seconds over 59
        "00:00:00:255",  // more frames than a timecode track can count
        "00:00:00:-1",
        "-0:00:00:00",
        "+1:00:00:00",
        "00-48-50-01",
        "00:48:50,01",
        "00;48;50;01",
        "00:48:5o:01",
        "00:48:50;01 extra",
        "1.5",
    ] {
        assert_eq!(None, Timecode::try_parse(text), "{text:?}");
    }
}

#[test]
fn writes_what_it_read() {
    for text in ["00:48:50;01", "00:48:50:01", "23:59:59:29", "00:00:59;119"] {
        assert_eq!(text, parse(text).to_string());
    }
}

/// The C# switches the thread's culture (ar-SA, de-DE, fa-IR) around these assertions. Rust's
/// formatting has no culture, so the assertions stand alone.
#[test]
fn writes_the_same_text_whatever_the_computers_region() {
    assert_eq!("01:02:03;04", Timecode::new(1, 2, 3, 4, true).unwrap().to_string());
    assert_eq!("01:02:03:04", parse("01:02:03:04").to_string());
}

#[test]
fn cannot_be_created_with_a_field_out_of_range() {
    for (hours, minutes, seconds, frames) in
        [(-1, 0, 0, 0), (24, 0, 0, 0), (0, 60, 0, 0), (0, 0, 60, 0), (0, 0, 0, -1), (0, 0, 0, 255)]
    {
        assert!(matches!(Timecode::new(hours, minutes, seconds, frames, false), Err(Error::ArgumentOutOfRange { .. })));
    }
}

// ---- drop-frame at 29.97 ------------------------------------------------

#[test]
fn the_agreed_case_thirty_frames_into_the_sample_clip() {
    assert_eq!("00:48:51;01", advance("00:48:50;01", 30, FPS_2997));
}

#[test]
fn drop_frame_skips_two_labels_at_the_start_of_a_minute() {
    for (start, frames, expected) in [
        ("00:00:59;29", 1, "00:01:00;02"), // minute 1 has no ;00 and ;01
        ("00:00:59;28", 1, "00:00:59;29"),
        ("00:00:59;28", 3, "00:01:00;03"),
        ("00:01:00;02", -1, "00:00:59;29"),
        ("00:48:50;01", 298, "00:48:59;29"),  // the sample clip: last frame of minute 48
        ("00:48:50;01", 299, "00:49:00;02"),  // and the first of minute 49
        ("00:00:00;00", 1800, "00:01:00;02"), // the first minute holds all 1800 frames
        ("00:01:00;02", 1798, "00:02:00;02"), // every other minute holds 1798
    ] {
        assert_eq!(expected, advance(start, frames, FPS_2997));
    }
}

#[test]
fn drop_frame_does_not_skip_in_minutes_divisible_by_ten() {
    for (start, frames, expected) in [
        ("00:09:59;29", 1, "00:10:00;00"), // every tenth minute keeps its first labels
        ("00:10:00;00", -1, "00:09:59;29"),
        ("00:19:59;29", 1, "00:20:00;00"),
        ("00:59:59;29", 1, "01:00:00;00"),
        ("00:10:59;29", 1, "00:11:00;02"),      // the minute after it drops again
        ("00:00:00;00", 17982, "00:10:00;00"),  // ten minutes: 1800 + 9 x 1798 frames
        ("00:00:00;00", 107892, "01:00:00;00"), // one hour: 6 x 17982
    ] {
        assert_eq!(expected, advance(start, frames, FPS_2997));
    }
}

#[test]
fn drop_frame_stays_on_the_clock() {
    // One hour of real time at 30000/1001 fps is 107892.1 frames; the timecode must read one hour
    // (non-drop counting would read 00:59:56:12).
    assert_eq!("01:00:00;00", advance("00:00:00;00", 107892, FPS_2997));
    assert_eq!("00:59:56:12", advance("00:00:00:00", 107892, FPS_2997));
}

// ---- drop-frame at 59.94 and 119.88 -------------------------------------

#[test]
fn drop_frame_at_5994_skips_four_labels() {
    for (start, frames, expected) in [
        ("00:00:59;59", 1, "00:01:00;04"), // four labels skipped
        ("00:01:00;04", -1, "00:00:59;59"),
        ("00:09:59;59", 1, "00:10:00;00"), // the tenth-minute exception
        ("00:48:50;01", 60, "00:48:51;01"),
        ("00:48:59;58", 2, "00:49:00;04"),
        ("00:00:00;00", 3600, "00:01:00;04"),
        ("00:00:00;00", 35964, "00:10:00;00"), // ten minutes: 3600 + 9 x 3596
        ("00:00:00;00", 215784, "01:00:00;00"),
    ] {
        assert_eq!(expected, advance(start, frames, FPS_5994));
    }
}

#[test]
fn drop_frame_at_11988_skips_eight_labels() {
    for (start, frames, expected) in [("00:00:59;119", 1, "00:01:00;08"), ("00:09:59;119", 1, "00:10:00;00")] {
        assert_eq!(expected, advance(start, frames, FPS_11988));
    }
}

// ---- non-drop -----------------------------------------------------------

#[test]
fn at_23976_counts_twenty_four_labels_per_second_non_drop() {
    for (start, frames, expected) in
        [("00:00:59:23", 1, "00:01:00:00"), ("00:59:59:23", 1, "01:00:00:00"), ("01:00:00:00", 24, "01:00:01:00")]
    {
        assert_eq!(expected, advance(start, frames, FPS_23976));
        assert_eq!(expected, advance(start, frames, FPS_24));
    }
}

#[test]
fn at_23976_a_drop_frame_source_is_counted_and_written_non_drop_because_no_drop_form_exists() {
    let result = parse("00:00:59;23").advanced_by(1, FPS_23976);

    assert_eq!(Some("00:01:00:00".to_string()), result.map(|timecode| timecode.to_string()));
    assert!(!result.unwrap().is_drop_frame());
}

#[test]
fn at_whole_number_rates_a_drop_frame_source_is_counted_non_drop() {
    for (start, frames_per_second, expected) in [
        ("00:00:59;29", 30, "00:01:00:00"), // exactly 30 fps has no drop-frame form either
        ("00:00:59;24", 25, "00:01:00:00"), // nor has 25
        ("00:00:59;59", 60, "00:01:00:00"),
    ] {
        assert_eq!(expected, advance(start, 1, Rational::new(frames_per_second, 1)));
    }
}

#[test]
fn a_non_drop_source_stays_non_drop_at_2997_the_flavour_is_not_guessed_from_the_rate() {
    for (start, frames, expected) in
        [("00:00:59:29", 1, "00:01:00:00"), ("00:48:50:01", 299, "00:49:00:00"), ("00:09:59:29", 1, "00:10:00:00")]
    {
        assert_eq!(expected, advance(start, frames, FPS_2997));
    }
}

#[test]
fn a_rate_written_as_decimal_fraction_still_counts_as_ntsc() {
    // Some containers state 29.97 as 2997/100, which is not exactly 30000/1001.
    assert_eq!("00:01:00;02", advance("00:00:59;29", 1, Rational::new(2997, 100)));
}

// ---- wrap-around ----------------------------------------------------------

#[test]
fn wraps_at_midnight_both_ways() {
    for (start, frames, expected, rate_code) in [
        ("23:59:59;29", 1, "00:00:00;00", 2997),
        ("00:00:00;00", -1, "23:59:59;29", 2997),
        ("23:59:59;59", 1, "00:00:00;00", 5994),
        ("23:59:59:24", 1, "00:00:00:00", 25),
        ("00:00:00:00", -1, "23:59:59:24", 25),
        ("23:59:59:23", 2, "00:00:00:01", 23976),
        ("12:00:00;00", 2589408, "12:00:00;00", 2997),  // a whole drop-frame day: 24 x 107892 frames
        ("12:00:00:00", 2160000, "12:00:00:00", 25),    // a whole day at 25 fps
        ("12:00:00;00", -5178816, "12:00:00;00", 2997), // two days back
    ] {
        assert_eq!(expected, advance(start, frames, rate_for_code(rate_code)));
    }
}

#[test]
fn advancing_by_zero_frames_changes_nothing() {
    assert_eq!("00:48:50;01", advance("00:48:50;01", 0, FPS_2997));
    assert_eq!("10:00:00:12", advance("10:00:00:12", 0, FPS_25));
}

// ---- labels that do not exist ----------------------------------------------

#[test]
fn a_label_that_does_not_exist_at_the_rate_cannot_be_counted() {
    for (text, rate_code) in [
        ("00:01:00;00", 2997), // skipped by drop-frame
        ("00:01:00;01", 2997),
        ("00:01:00;03", 5994),
        ("00:00:00:30", 2997), // frames field as large as the rate
        ("00:00:00:25", 25),
        ("00:00:00:24", 23976),
    ] {
        let rate = rate_for_code(rate_code);
        let timecode = parse(text);

        assert!(!timecode.can_count_at(rate));
        assert_eq!(None, timecode.advanced_by(0, rate));
        assert_eq!(None, timecode.advanced_by(100, rate));
    }
}

#[test]
fn labels_that_do_exist_can_be_counted() {
    for (text, rate_code) in [
        ("00:10:00;00", 2997), // tenth minute: the label exists
        ("00:01:00;02", 2997),
        ("00:01:01;00", 2997), // only second 0 of the minute loses labels
        ("00:10:00;03", 5994),
        ("00:00:00:30", 5994),
        ("00:01:00:00", 2997), // non-drop: nothing is skipped
    ] {
        let rate = if rate_code == 2997 { FPS_2997 } else { FPS_5994 };
        assert!(parse(text).can_count_at(rate));
    }
}

#[test]
fn without_a_usable_frame_rate_nothing_can_be_counted() {
    for (numerator, denominator) in [
        (0, 0), // unknown
        (0, 1),
        (30000, 0),
        (-25, 1),
        (1, 4),    // a quarter of a frame per second rounds to zero labels
        (1000, 1), // more than a timecode track can count
    ] {
        let rate = Rational::new(numerator, denominator);

        assert!(!parse("00:00:00:00").can_count_at(rate));
        assert_eq!(None, parse("00:00:00:00").advanced_by(1, rate));
    }
}

// ---- the counting itself, against a walk through all labels -------------------

/// Every label of the first `minute_count` minutes in the order a camera shows them, made the
/// slow way: count hours, minutes, seconds and frames up, and leave out the drop-frame labels.
fn labels_in_order(labels_per_second: i32, skipped_per_minute: i32, minute_count: i32) -> Vec<String> {
    let separator = if skipped_per_minute > 0 { ';' } else { ':' };
    let mut labels = Vec::new();
    for minute_of_day in 0..minute_count {
        for second in 0..60 {
            for frame in 0..labels_per_second {
                let is_skipped = second == 0 && frame < skipped_per_minute && minute_of_day % 10 != 0;
                if !is_skipped {
                    labels.push(format!("{:02}:{:02}:{second:02}{separator}{frame:02}", minute_of_day / 60, minute_of_day % 60));
                }
            }
        }
    }

    labels
}

#[test]
fn frame_numbers_and_labels_agree_with_a_walk_through_every_label_of_seventy_minutes() {
    for (labels_per_second, skipped_per_minute) in [
        (30, 2), // 29.97 drop-frame
        (60, 4), // 59.94 drop-frame
        (30, 0), // 29.97 non-drop
        (24, 0),
        (25, 0),
    ] {
        let counting = TimecodeCounting::new(labels_per_second, skipped_per_minute);

        for (frame_number, label) in (0_i64..).zip(labels_in_order(labels_per_second, skipped_per_minute, 70)) {
            assert_eq!(label, counting.get_timecode(frame_number).to_string());
            assert_eq!(Some(frame_number), counting.try_get_frame_number(parse(&label)));
        }
    }
}

#[test]
fn a_day_holds_the_right_number_of_frames_and_its_last_frame_is_just_before_midnight() {
    for (labels_per_second, skipped_per_minute, frames_per_day) in [
        (30, 2, 2589408_i64), // 24 h x 6 x 17982
        (60, 4, 5178816),
        (30, 0, 2592000),
        (24, 0, 2073600),
        (25, 0, 2160000),
    ] {
        let counting = TimecodeCounting::new(labels_per_second, skipped_per_minute);

        assert_eq!(frames_per_day, counting.frames_per_day());
        let last = counting.get_timecode(frames_per_day - 1);
        assert_eq!((23, 59, 59, labels_per_second - 1), (last.hours(), last.minutes(), last.seconds(), last.frames()));
        assert_eq!(Timecode::new(0, 0, 0, 0, skipped_per_minute > 0).unwrap(), counting.get_timecode(frames_per_day));
    }
}

#[test]
fn the_counting_follows_the_rate_and_the_sources_flavour() {
    for (numerator, denominator, source_is_drop_frame, labels_per_second, skipped_per_minute) in [
        (30000, 1001, true, 30, 2),
        (60000, 1001, true, 60, 4),
        (120000, 1001, true, 120, 8),
        (30000, 1001, false, 30, 0), // the source says non-drop
        (24000, 1001, true, 24, 0),  // no drop-frame form
        (30, 1, true, 30, 0),
        (60, 1, true, 60, 0),
        (25, 1, true, 25, 0),
        (50, 1, false, 50, 0),
        (2997, 100, true, 30, 2),
        (25, 2, false, 13, 0), // 12.5 fps rounds up, as FFmpeg does
    ] {
        let counting = TimecodeCounting::for_rate(Rational::new(numerator, denominator), source_is_drop_frame);

        assert_eq!(Some(TimecodeCounting::new(labels_per_second, skipped_per_minute)), counting);
    }
}
