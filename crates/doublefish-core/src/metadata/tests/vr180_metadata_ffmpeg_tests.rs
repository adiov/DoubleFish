//! Port of tests/DoubleFish.Core.Tests/Metadata/Vr180MetadataFFmpegTests.cs.
//!
//! End-to-end check against real encoder output: FFmpeg writes a small clip, the injector tags
//! it, and FFmpeg's own demuxer must then (a) report the stereo and spherical side data, (b)
//! decode exactly the same frames and audio as before, and (c) see no change from a second
//! injection. Skipped when ffmpeg/ffprobe are not installed.

use std::path::Path;

use super::ffmpeg_for_metadata_tests;
use crate::metadata::{vr180_metadata_injector, vr180_metadata_reader};
use crate::support::test_support::ScratchFolder;

#[test]
fn injected_file_is_reported_as_vr180_by_ffprobe_and_decodes_unchanged() {
    if ffmpeg_for_metadata_tests::skip_because_tools_are_missing("injected_file_is_reported_as_vr180_by_ffprobe_and_decodes_unchanged") {
        return;
    }

    let folder = ScratchFolder::new("doublefish-metadata-ffmpeg-tests");
    for (codec, extension, faststart, with_audio) in [
        ("h264", ".mp4", false, false),
        ("h264", ".mp4", false, true),
        ("h264", ".mp4", true, false),
        ("h264", ".mp4", true, true),
        ("hevc", ".mp4", false, true),
        ("hevc", ".mp4", true, true),
        ("hevc", ".mov", true, false),
        ("prores", ".mov", false, false),
        ("prores", ".mov", false, true),
        ("prores", ".mov", true, true),
    ] {
        let row = format!("{codec}, {extension}, {faststart}, {with_audio}");
        let path = folder.path_text_of(&format!(
            "{codec}-{}-{}{extension}",
            if faststart { "faststart" } else { "normal" },
            if with_audio { "audio" } else { "silent" }
        ));
        encode_test_clip(&path, codec, extension, faststart, with_audio);
        let decoded_before = hash_decoded_frames(&path);
        let size_before = std::fs::metadata(&path).unwrap().len();

        vr180_metadata_injector::inject(Path::new(&path)).unwrap();
        let injected_once = std::fs::read(&path).unwrap();
        vr180_metadata_injector::inject(Path::new(&path)).unwrap();
        let injected_twice = std::fs::read(&path).unwrap();

        // (a) FFmpeg's demuxer sees both boxes.
        let stream_report =
            ffmpeg_for_metadata_tests::run_ffprobe(&["-v", "error", "-select_streams", "v:0", "-show_streams", &path]).standard_output;
        assert!(stream_report.contains("side_data_type=Stereo 3D"), "{row}\n{stream_report}");
        assert!(stream_report.contains("type=side by side"), "{row}\n{stream_report}");
        assert!(stream_report.contains("side_data_type=Spherical Mapping"), "{row}\n{stream_report}");
        assert!(stream_report.contains("projection=tiled equirectangular"), "{row}\n{stream_report}");
        assert_bounds_crop_half_of_the_full_width(&stream_report, 256);

        // (b) Every frame and audio packet decodes to the same content, with no decoder complaints.
        let decode = ffmpeg_for_metadata_tests::run_ffmpeg(&["-v", "error", "-i", &path, "-map", "0", "-f", "null", "-"]);
        assert_eq!(0, decode.exit_code, "{row}");
        assert_eq!("", decode.standard_error.trim(), "{row}");
        assert_eq!(decoded_before, hash_decoded_frames(&path), "{row}");

        // (c) Idempotent, and exactly the size of the two boxes larger.
        assert_eq!(size_before + 104, injected_once.len() as u64, "{row}");
        assert_eq!(injected_once, injected_twice, "{row}");

        assert!(vr180_metadata_reader::read(Path::new(&path)).unwrap().is_vr180_side_by_side(), "{row}");
    }
}

/// ffprobe prints the equirectangular bounds as pixels of padding around the stored picture. For
/// VR180 the stored 256 pixel wide picture is half of a full 512 pixel panorama, so left + right
/// padding must be 256, split evenly (FFmpeg's integer rounding gives 129 + 127).
fn assert_bounds_crop_half_of_the_full_width(stream_report: &str, stored_width_pixels: i32) {
    let left = read_integer_field(stream_report, "bound_left");
    let right = read_integer_field(stream_report, "bound_right");

    assert_eq!(stored_width_pixels, left + right);
    assert!((-2..=2).contains(&(left - right)), "{left} - {right}");
    assert_eq!(0, read_integer_field(stream_report, "bound_top"));
    assert_eq!(0, read_integer_field(stream_report, "bound_bottom"));
}

fn read_integer_field(report: &str, name: &str) -> i32 {
    let prefix = format!("{name}=");
    for line in report.split('\n') {
        if let Some(value) = line.trim().strip_prefix(&prefix) {
            return value.parse().expect("an integer");
        }
    }

    panic!("ffprobe did not print '{name}'. Output was:\n{report}");
}

/// One second of a 256 x 128 test pattern at 10 frames per second, optionally with a sine tone.
fn encode_test_clip(path: &str, codec: &str, extension: &str, faststart: bool, with_audio: bool) {
    let mut arguments: Vec<&str> = vec!["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=256x128:rate=10"];

    if with_audio {
        arguments.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]);
    }

    arguments.extend(["-t", "1"]);
    match codec {
        "h264" => arguments.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        "hevc" => arguments.extend(["-c:v", "libx265", "-x265-params", "log-level=error", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]),
        "prores" => arguments.extend(["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]),
        _ => panic!("unknown codec {codec}"),
    }

    if with_audio {
        arguments.extend(["-c:a", if extension == ".mov" { "pcm_s16le" } else { "aac" }]);
    }

    if faststart {
        arguments.extend(["-movflags", "+faststart"]);
    }

    arguments.push(path);

    let result = ffmpeg_for_metadata_tests::run_ffmpeg(&arguments);
    assert!(result.exit_code == 0, "ffmpeg could not create the test clip: {}", result.standard_error);
}

/// Decodes all streams and returns FFmpeg's "framemd5" listing: one line per decoded video frame
/// and audio packet with its timestamp and MD5. Equal listings mean equal frame counts, timing
/// and content.
fn hash_decoded_frames(path: &str) -> String {
    let result = ffmpeg_for_metadata_tests::run_ffmpeg(&["-v", "error", "-i", path, "-map", "0", "-f", "framemd5", "-"]);
    assert_eq!(0, result.exit_code);
    assert_eq!("", result.standard_error.trim());
    assert!(
        result.standard_output.split('\n').filter(|line| line.starts_with("0,")).count() == 10,
        "expected 10 decoded video frames"
    );
    result.standard_output
}
