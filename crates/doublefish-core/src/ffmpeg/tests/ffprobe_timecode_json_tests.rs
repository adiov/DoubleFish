//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FFprobeTimecodeJsonTests.cs.
//!
//! Reading the start timecode, the video's start time and its time unit from ffprobe's JSON. The
//! samples copy the fields ffprobe 7.1.1 printed for real files of each kind (a camera MP4, the
//! camera maker's export, FFmpeg's own MP4, MXF, Matroska), reduced to what the parser reads.

use crate::api::{MediaInfo, Rational, Timecode, TrimRange};
use crate::ffmpeg::ffprobe_json_parser;
use crate::support::test_support::assert_equal_precision;
use crate::timing::source_timecode_readout;
use crate::TimeSpan;

const CLIP_PATH: &str = r"C:\clips\example.mp4";

const VIDEO_STREAM: &str = r#"{ "index": 0, "codec_type": "video", "codec_name": "hevc", "width": 3840, "height": 2160, "pix_fmt": "yuv422p10le", "avg_frame_rate": "30000/1001", "time_base": "1/30000", "start_time": "0.000000" }"#;

/// The C# `Parse(streams, format)`; its default for `format` is "{ }" ([`parse_streams`]).
fn parse(streams: &str, format: &str) -> MediaInfo {
    ffprobe_json_parser::parse(&format!(r#"{{ "streams": [ {streams} ], "format": {format} }}"#), CLIP_PATH).unwrap()
}

fn parse_streams(streams: &str) -> MediaInfo {
    parse(streams, "{ }")
}

fn start_timecode_text(info: &MediaInfo) -> Option<String> {
    info.start_timecode.map(|timecode| timecode.to_string())
}

#[test]
fn camera_mp4_timecode_track_and_file_tag_no_tag_on_the_video_stream() {
    // The camera's own file: the timecode track is not linked to the video track, so ffprobe
    // shows the timecode on the track and on the file.
    let streams = format!(
        "{VIDEO_STREAM}{}",
        r#"
        , { "index": 1, "codec_type": "audio", "codec_name": "aac", "avg_frame_rate": "0/0" }
        , { "index": 2, "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "30000/1001", "tags": { "language": "eng", "timecode": "00:48:50;01" } }
        , { "index": 3, "codec_type": "data", "codec_tag_string": "cndm", "avg_frame_rate": "0/0", "tags": { "language": "eng" } }
        "#
    );
    let info = parse(&streams, r#"{ "start_time": "0.000000", "tags": { "major_brand": "XFVC", "timecode": "00:48:50;01" } }"#);

    assert_eq!(Some(Timecode::new(0, 48, 50, 1, true).unwrap()), info.start_timecode);
    assert_eq!(Rational::new(1, 30000), info.video_time_base);
    assert_eq!(TimeSpan::ZERO, info.video_start_time);
}

#[test]
fn ffmpegs_own_mp4_tag_on_the_video_stream_and_the_track_none_on_the_file() {
    let info = parse_streams(
        r#"
        { "index": 0, "codec_type": "video", "codec_name": "h264", "width": 512, "height": 256, "pix_fmt": "yuv420p", "avg_frame_rate": "30000/1001", "time_base": "1/30000", "tags": { "handler_name": "VideoHandler", "timecode": "00:48:51;01" } }
        , { "index": 1, "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "30000/1001", "tags": { "handler_name": "TimeCodeHandler", "timecode": "00:48:51;01" } }
        "#,
    );

    assert_eq!(Some("00:48:51;01"), start_timecode_text(&info).as_deref());
}

#[test]
fn file_tag_only_is_read_whatever_its_capitalisation() {
    // "timecode": MXF; "TIMECODE": Matroska.
    for tag_name in ["timecode", "TIMECODE"] {
        let info = parse(VIDEO_STREAM, &format!(r#"{{ "tags": {{ "{tag_name}": "10:00:00:00" }} }}"#));

        assert_eq!(Some(Timecode::new(10, 0, 0, 0, false).unwrap()), info.start_timecode, "{tag_name}");
    }
}

#[test]
fn the_video_streams_own_tag_wins_over_the_track_and_the_file() {
    let info = parse(
        r#"
        { "index": 0, "codec_type": "video", "codec_name": "h264", "width": 512, "height": 256, "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "tags": { "timecode": "01:00:00:00" } }
        , { "index": 1, "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "25/1", "tags": { "timecode": "02:00:00:00" } }
        "#,
        r#"{ "tags": { "timecode": "03:00:00:00" } }"#,
    );

    assert_eq!(Some("01:00:00:00"), start_timecode_text(&info).as_deref());
}

#[test]
fn an_unreadable_tag_is_skipped_and_the_next_place_is_used() {
    let info = parse(
        r#"
        { "index": 0, "codec_type": "video", "codec_name": "h264", "width": 512, "height": 256, "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "tags": { "timecode": "n/a" } }
        "#,
        r#"{ "tags": { "timecode": "03:00:00:00" } }"#,
    );

    assert_eq!(Some("03:00:00:00"), start_timecode_text(&info).as_deref());
}

#[test]
fn no_timecode_or_a_malformed_one_gives_none() {
    for format in [
        r#"{ }"#,
        r#"{ "tags": { "creation_time": "2026-02-23T01:16:32.000000Z" } }"#,
        r#"{ "tags": { "timecode": "" } }"#,
        r#"{ "tags": { "timecode": "not a timecode" } }"#,
        r#"{ "tags": { "timecode": "25:00:00:00" } }"#,
        r#"{ "tags": { "timecode": 12 } }"#,
        r#"{ "tags": "broken" }"#,
    ] {
        assert_eq!(None, parse(VIDEO_STREAM, format).start_timecode, "{format}");
    }
}

#[test]
fn a_timecode_track_that_counts_at_another_rate_than_the_picture_is_not_carried_over() {
    // 59.94 fps picture labelled with a 29.97 fps timecode: one label lasts two frames.
    const VIDEO: &str = r#"{ "index": 0, "codec_type": "video", "codec_name": "hevc", "width": 3840, "height": 2160, "pix_fmt": "yuv420p", "avg_frame_rate": "60000/1001", "time_base": "1/60000" }"#;
    let streams = format!(
        "{VIDEO}{}",
        r#", { "index": 1, "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "30000/1001", "tags": { "timecode": "00:48:50;01" } }"#
    );
    let info = parse(&streams, r#"{ "tags": { "timecode": "00:48:50;01" } }"#);

    assert_eq!(None, info.start_timecode);
}

#[test]
fn a_timecode_track_without_a_stated_rate_is_trusted() {
    let streams = format!(
        "{VIDEO_STREAM}{}",
        r#", { "index": 1, "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "0/0", "tags": { "timecode": "00:48:50;01" } }"#
    );
    let info = parse_streams(&streams);

    assert_eq!(Some("00:48:50;01"), start_timecode_text(&info).as_deref());
}

#[test]
fn video_start_time_is_measured_from_the_start_of_the_file() {
    // Picture 0.52 s after the sound.
    let late = parse(
        r#"
        { "index": 0, "codec_type": "video", "codec_name": "h264", "width": 640, "height": 320, "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "time_base": "1/12800", "start_time": "0.520000" }
        , { "index": 1, "codec_type": "audio", "codec_name": "aac", "start_time": "0.000000" }
        "#,
        r#"{ "start_time": "0.000000" }"#,
    );
    assert_equal_precision(0.52, late.video_start_time.total_seconds(), 6);
    assert_eq!(Rational::new(1, 12800), late.video_time_base);

    // A file whose streams all start at 10 s: the picture is not late within the file.
    let shifted = parse(
        r#"{ "index": 0, "codec_type": "video", "codec_name": "h264", "width": 640, "height": 320, "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "time_base": "1/90000", "start_time": "10.000000" }"#,
        r#"{ "start_time": "10.000000" }"#,
    );
    assert_eq!(TimeSpan::ZERO, shifted.video_start_time);
}

#[test]
fn missing_start_times_and_time_base_give_zero_and_unknown() {
    let info = parse_streams(
        r#"{ "index": 0, "codec_type": "video", "codec_name": "h264", "width": 640, "height": 320, "pix_fmt": "yuv420p", "avg_frame_rate": "25/1" }"#,
    );

    assert_eq!(TimeSpan::ZERO, info.video_start_time);
    assert!(!info.video_time_base.is_valid());
    assert_eq!(None, info.start_timecode);
}

#[test]
fn a_time_unit_that_is_not_one_over_something_is_kept_exactly() {
    // MXF states 1001/30000.
    let info = parse_streams(
        r#"{ "index": 0, "codec_type": "video", "codec_name": "mpeg2video", "width": 1920, "height": 1080, "pix_fmt": "yuv422p", "avg_frame_rate": "30000/1001", "time_base": "1001/30000" }"#,
    );

    assert_eq!(Rational::new(1001, 30000), info.video_time_base);
}

#[test]
fn clip_and_selection_show_the_last_included_source_label() {
    for (frame_count, timecode, expected_end, expected_first, expected_last) in [
        (r#" "8" "#, "00:29:59;58", "00:30:00;05", "00:30:00;01", "00:30:00;02"),
        ("8", "00:29:59:58", "00:30:00:05", "00:30:00:01", "00:30:00:02"),
        ("8", "00:30:59;58", "00:31:00;09", "00:31:00;05", "00:31:00;06"),
    ] {
        let source = parse_streams(&format!(
            r#"
            {{ "codec_type": "video", "codec_name": "craw", "width": 8192, "height": 4320,
              "avg_frame_rate": "60000/1001", "r_frame_rate": "120000/2002", "time_base": "1/60000",
              "nb_frames": {frame_count}, "tags": {{ "timecode": "{timecode}" }} }}
            "#
        ));

        assert_eq!(Some(expected_end.to_string()), source_timecode_readout::end(&source).map(|end| end.to_string()));

        let trim = TrimRange::new(
            Some(TimeSpan::from_seconds(3.0 * 1001.0 / 60000.0)),
            Some(TimeSpan::from_seconds(5.0 * 1001.0 / 60000.0)),
        );
        let labels = source_timecode_readout::selection_of_trim(&source, &trim).unwrap();
        assert_eq!(Some(expected_first.to_string()), first_label(labels));
        assert_eq!(Some(expected_last.to_string()), last_label(labels));
        assert_eq!(
            Some(timecode.to_string()),
            first_label(source_timecode_readout::selection_of_trim(&source, &TrimRange::new(None, trim.out)).unwrap())
        );
        assert_eq!(
            Some(expected_end.to_string()),
            last_label(source_timecode_readout::selection_of_trim(&source, &TrimRange::new(trim.r#in, None)).unwrap())
        );
        assert_eq!(None, source_timecode_readout::selection_of_trim(&source, &TrimRange::new(trim.r#in, trim.r#in)).unwrap());
    }
}

/// `labels?.First.ToString()`.
fn first_label(labels: Option<(Timecode, Timecode)>) -> Option<String> {
    labels.map(|(first, _)| first.to_string())
}

/// `labels?.Last.ToString()`.
fn last_label(labels: Option<(Timecode, Timecode)>) -> Option<String> {
    labels.map(|(_, last)| last.to_string())
}

#[test]
fn insufficient_timing_metadata_leaves_the_unknown_labels_hidden() {
    for (frame_count_property, average_rate, nominal_rate) in [
        ("", "60000/1001", "60000/1001"),
        (r#", "nb_frames": "N/A" "#, "60000/1001", "60000/1001"),
        (r#", "nb_frames": 0 "#, "60000/1001", "60000/1001"),
        (r#", "nb_frames": 8 "#, "0/0", "0/0"),
        (r#", "nb_frames": 8 "#, "60000/1001", "60/1"),
        (r#", "nb_frames": 8 "#, "60/1", "60/1"),
    ] {
        let source = parse_streams(&format!(
            r#"
            {{ "codec_type": "video", "codec_name": "craw", "width": 8192, "height": 4320,
              "avg_frame_rate": "{average_rate}", "r_frame_rate": "{nominal_rate}",
              "duration": "0.133467", "tags": {{ "timecode": "00:04:40;10" }} {frame_count_property} }}
            "#
        ));

        assert_eq!(None, source_timecode_readout::end(&source), "{frame_count_property} {average_rate} {nominal_rate}");
        assert_eq!(None, source_timecode_readout::selection_of_trim(&source, &TrimRange::WHOLE_CLIP).unwrap());
    }
}

#[test]
fn export_range_counts_frames_without_timecode_and_falls_back_for_variable_rate() {
    let source = parse_streams(
        r#"
        { "codec_type": "video", "codec_name": "craw", "width": 8192, "height": 4320,
          "avg_frame_rate": "60000/1001", "r_frame_rate": "60000/1001", "nb_frames": 8 }
        "#,
    );
    let trim = TrimRange::new(None, Some(TimeSpan::from_seconds(0.033366)));
    assert_eq!(Some(2), source_timecode_readout::selected_frames(&source, &trim).unwrap().map(|(_, count)| count));
    assert_eq!(
        Some(6),
        source_timecode_readout::selected_frames(&source, &TrimRange::new(trim.out, None)).unwrap().map(|(_, count)| count)
    );
    assert_eq!(
        None,
        source_timecode_readout::selected_frames(&MediaInfo { has_matching_video_frame_rates: false, ..source.clone() }, &trim).unwrap()
    );
}