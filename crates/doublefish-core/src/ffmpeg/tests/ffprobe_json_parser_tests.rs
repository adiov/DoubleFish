//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FFprobeJsonParserTests.cs.
//!
//! Tests the reading of ffprobe's JSON with hand-written samples, so that unusual files (Matroska
//! durations, cover art, missing tags) are covered without needing such files.

use crate::api::Rational;
use crate::ffmpeg::ffprobe_json_parser;
use crate::ffmpeg::Error;
use crate::support::test_support::assert_equal_precision;
use crate::TimeSpan;

const CLIP_PATH: &str = r"C:\clips\example.mp4";

/// The message of the `InvalidDataException` that parsing `json` fails with.
#[track_caller]
fn invalid_data_message(json: &str) -> String {
    match ffprobe_json_parser::parse(json, CLIP_PATH) {
        Err(Error::InvalidData(message)) => message,
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn reads_a_camera_style_clip() {
    let json = r#"
        {
          "streams": [
            { "index": 0, "codec_name": "hevc", "codec_type": "video", "width": 8192, "height": 4096,
              "pix_fmt": "yuv422p10le", "color_range": "pc", "color_space": "bt709",
              "color_transfer": "bt709", "color_primaries": "bt709",
              "r_frame_rate": "30000/1001", "avg_frame_rate": "30000/1001",
              "duration": "30.930900", "disposition": { "attached_pic": 0 } },
            { "index": 1, "codec_name": "aac", "codec_type": "audio", "avg_frame_rate": "0/0" }
          ],
          "format": { "duration": "30.976000" }
        }
        "#;

    let info = ffprobe_json_parser::parse(json, CLIP_PATH).unwrap();

    assert_eq!(CLIP_PATH, info.path);
    assert_eq!(8192, info.width);
    assert_eq!(4096, info.height);
    assert_eq!(Rational::new(30000, 1001), info.frame_rate);
    assert_equal_precision(30.9309, info.duration.total_seconds(), 4);
    assert_eq!("hevc", info.video_codec);
    assert_eq!("yuv422p10le", info.pixel_format);
    assert_eq!(10, info.bit_depth);
    assert_eq!(Some("bt709"), info.color_primaries.as_deref());
    assert_eq!(Some("bt709"), info.color_transfer.as_deref());
    assert_eq!(Some("bt709"), info.color_matrix.as_deref());
    assert_eq!(Some("pc"), info.color_range.as_deref());
    assert!(info.has_audio);
    assert_eq!(Some("aac"), info.audio_codec.as_deref());
    assert_eq!(927, info.estimated_frame_count());
}

#[test]
fn reads_reported_audio_layout_rate_and_depth() {
    for (tracks, channels, codec, raw_bits, nominal_bits, expected_depth) in
        [(4, 1, "pcm_s24be", "24", 32, 24), (1, 4, "pcm_s16be", "N/A", 16, 16), (1, 2, "aac", "N/A", 0, 0)]
    {
        let audio = format!(
            r#"{{ "codec_type": "audio", "codec_name": "{codec}", "channels": {channels},
              "sample_rate": "48000", "bits_per_raw_sample": "{raw_bits}", "bits_per_sample": {nominal_bits} }}"#
        );
        let json = format!(
            r#"{{ "streams": [ {{ "codec_type": "video", "width": 3840, "height": 2160 }},
              {} ] }}"#,
            vec![audio; tracks as usize].join(",")
        );

        let info = ffprobe_json_parser::parse(&json, CLIP_PATH).unwrap();

        assert_eq!(tracks, info.audio_stream_count);
        assert_eq!(tracks * channels, info.audio_channel_count);
        assert_eq!(48000, info.audio_sample_rate);
        assert_eq!(expected_depth, info.audio_bit_depth);
    }
}

#[test]
fn omits_clip_wide_rate_and_depth_when_audio_tracks_differ() {
    let json = r#"
        { "streams": [ { "codec_type": "video", "width": 3840, "height": 2160 },
          { "codec_type": "audio", "channels": 1, "sample_rate": "48000", "bits_per_sample": 24 },
          { "codec_type": "audio", "channels": 2, "sample_rate": "44100", "bits_per_sample": 16 },
          { "codec_type": "audio", "channels": 1, "sample_rate": "48000", "bits_per_sample": 24 } ] }
        "#;

    let info = ffprobe_json_parser::parse(json, CLIP_PATH).unwrap();

    assert_eq!(3, info.audio_stream_count);
    assert_eq!(4, info.audio_channel_count);
    assert_eq!(48000, info.first_audio_sample_rate);
    assert_eq!(0, info.audio_sample_rate);
    assert_eq!(0, info.audio_bit_depth);
}

#[test]
fn untagged_colour_becomes_null() {
    let json = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "color_range": "unknown", "color_space": "unspecified",
                         "avg_frame_rate": "25/1", "duration": "3.0" } ] }
        "#;

    let info = ffprobe_json_parser::parse(json, CLIP_PATH).unwrap();

    assert_eq!(None, info.color_primaries);
    assert_eq!(None, info.color_transfer);
    assert_eq!(None, info.color_matrix);
    assert_eq!(None, info.color_range);
    assert!(!info.has_audio);
    assert_eq!(None, info.audio_codec);
    assert_eq!(8, info.bit_depth);
}

#[test]
fn duration_falls_back_to_the_matroska_tag_then_to_the_container() {
    let with_tag = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "25/1",
                         "tags": { "DURATION": "00:01:02.500000000" } } ],
          "format": { "duration": "99.0" } }
        "#;
    let container_only = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "duration": "N/A" } ],
          "format": { "duration": "12.250000" } }
        "#;
    let unknown = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "25/1" } ],
          "format": { } }
        "#;

    assert_eq!(TimeSpan::from_seconds(62.5), ffprobe_json_parser::parse(with_tag, CLIP_PATH).unwrap().duration);
    assert_eq!(TimeSpan::from_seconds(12.25), ffprobe_json_parser::parse(container_only, CLIP_PATH).unwrap().duration);
    assert_eq!(TimeSpan::ZERO, ffprobe_json_parser::parse(unknown, CLIP_PATH).unwrap().duration);
}

#[test]
fn frame_rate_falls_back_to_the_base_rate_and_then_to_invalid() {
    let base_rate_only = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "0/0", "r_frame_rate": "60000/1001" } ] }
        "#;
    let no_rate = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 640, "height": 320,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "0/0", "r_frame_rate": "0/0" } ] }
        "#;

    assert_eq!(Rational::new(60000, 1001), ffprobe_json_parser::parse(base_rate_only, CLIP_PATH).unwrap().frame_rate);

    let without_rate = ffprobe_json_parser::parse(no_rate, CLIP_PATH).unwrap();
    assert!(!without_rate.frame_rate.is_valid());
    assert_eq!(0, without_rate.estimated_frame_count());
}

#[test]
fn takes_the_first_real_video_stream_not_the_cover_art() {
    let json = r#"
        { "streams": [
            { "codec_name": "mjpeg", "codec_type": "video", "width": 500, "height": 500, "pix_fmt": "yuvj420p",
              "disposition": { "attached_pic": 1 } },
            { "codec_name": "pcm_s16le", "codec_type": "audio" },
            { "codec_name": "hevc", "codec_type": "video", "width": 4096, "height": 2048, "pix_fmt": "yuv420p10le",
              "avg_frame_rate": "24/1", "disposition": { "attached_pic": 0 } },
            { "codec_name": "h264", "codec_type": "video", "width": 320, "height": 160, "pix_fmt": "yuv420p" }
          ] }
        "#;

    let info = ffprobe_json_parser::parse(json, CLIP_PATH).unwrap();

    assert_eq!("hevc", info.video_codec);
    assert_eq!(4096, info.width);
    assert_eq!(Some("pcm_s16le"), info.audio_codec.as_deref());
}

#[test]
fn rotation_is_ignored() {
    // A phone clip recorded upright: stored 1920 x 1080 with a rotation of 90 degrees in the
    // side data. The stored size is reported.
    let json = r#"
        { "streams": [ { "codec_name": "h264", "codec_type": "video", "width": 1920, "height": 1080,
                         "pix_fmt": "yuv420p", "avg_frame_rate": "30/1", "duration": "1.0",
                         "tags": { "rotate": "90" },
                         "side_data_list": [ { "side_data_type": "Display Matrix", "rotation": -90 } ] } ] }
        "#;

    let info = ffprobe_json_parser::parse(json, CLIP_PATH).unwrap();

    assert_eq!(1920, info.width);
    assert_eq!(1080, info.height);
}

#[test]
fn audio_only_file_is_reported_as_such() {
    let json = r#"{ "streams": [ { "codec_name": "aac", "codec_type": "audio" } ], "format": { "duration": "1.0" } }"#;

    let message = invalid_data_message(json);

    assert!(message.contains("no video stream"), "{message}");
    assert!(message.contains("only audio"), "{message}");
    assert!(message.contains(CLIP_PATH), "{message}");
}

#[test]
fn file_without_any_video_is_rejected() {
    for json in ["{ }", r#"{ "streams": [ ] }"#, r#"{ "streams": [ { "codec_type": "subtitle" } ] }"#] {
        let message = invalid_data_message(json);

        assert!(message.contains("no video stream"), "{message}");
    }
}

#[test]
fn broken_json_is_rejected_with_invalid_data() {
    invalid_data_message("{ \"streams\": [");
}

#[test]
fn bit_depth_comes_from_the_pixel_format_name() {
    for (pixel_format, expected_bit_depth) in [
        ("yuv420p", 8),
        ("yuvj420p", 8),
        ("nv12", 8),
        ("rgb24", 8),
        ("gbrp", 8),
        ("gray", 8),
        ("yuv420p10le", 10),
        ("yuv422p10le", 10),
        ("yuv422p10be", 10),
        ("yuv444p12le", 12),
        ("yuva444p10le", 10),
        ("gbrp10le", 10),
        ("gbrap16le", 16),
        ("gray10le", 10),
        ("p010le", 10),
        ("p016le", 16),
        ("p210le", 10),
        ("rgb48le", 16),
        ("rgba64be", 16),
    ] {
        assert_eq!(Some(expected_bit_depth), ffprobe_json_parser::bit_depth_from_pixel_format(Some(pixel_format)), "{pixel_format}");
    }
}

#[test]
fn bit_depth_falls_back_to_bits_per_raw_sample_when_the_pixel_format_is_missing() {
    let json = r#"
        { "streams": [ { "codec_name": "prores", "codec_type": "video", "width": 640, "height": 320,
                         "bits_per_raw_sample": "10", "avg_frame_rate": "25/1" } ] }
        "#;

    assert_eq!(10, ffprobe_json_parser::parse(json, CLIP_PATH).unwrap().bit_depth);
    assert_eq!(None, ffprobe_json_parser::bit_depth_from_pixel_format(Some("")));
}
