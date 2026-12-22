//! Resolve links written through the same command dispatcher as the executable.

use std::fs;
use std::path::Path;

use doublefish_core::api::{ProjectionMode, TheaterCrop, VideoOutputLayout};
use doublefish_core::corrections::automatic_stabilization;
use doublefish_core::ffmpeg::{media_probe, recording_frame_count};
use doublefish_core::link::{link_file_path, ClipLink, RecordingCheck};
use doublefish_core::CancellationToken;

use super::synthetic_clip::{box_of, exif, jpeg, ExifOptions, METADATA_CONTAINER_IDENTIFIER};
use super::test_support::{ffmpeg_or_skip, run_ffmpeg, TemporaryDirectory};
use crate::commands::convert_command;
use crate::{exit_codes, program};

fn run(arguments: &[&str]) -> i32 {
    program::main_with_token(arguments, &CancellationToken::none())
}

#[test]
fn link_rejects_bad_options_and_protects_the_input_even_with_overwrite() {
    let folder = TemporaryDirectory::new();
    let input = folder.file("clip.mp4");
    let alias = folder.file("alias.mp4");
    fs::write(&input, b"recording").unwrap();
    fs::hard_link(&input, &alias).unwrap();
    for path in [&input, &alias] {
        assert_eq!(run(&["link", &input, "--out", path, "--overwrite"]), exit_codes::FAILED);
        assert_eq!(fs::read(path).unwrap(), b"recording");
    }
    assert_eq!(run(&["link", &input, "--theater-crop", "4:3"]), exit_codes::USAGE_ERROR);
    assert_eq!(run(&["link", &input, "--layout", "other"]), exit_codes::USAGE_ERROR);
    assert_eq!(run(&["link", &input, "--out="]), exit_codes::USAGE_ERROR);
    assert_eq!(run(&["link", &input, "--in", "2"]), exit_codes::USAGE_ERROR);
}

/// FFmpeg writes the movie header after the media. Append a synthetic camera thumbnail to
/// that header without shifting any media offsets.
fn insert_calibration(input: &str) {
    let mut bytes = fs::read(input).unwrap();
    let mut start = 0;
    loop {
        let length = u32::from_be_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
        assert!(length >= 8);
        if &bytes[start + 4..start + 8] == b"moov" {
            assert_eq!(start + length, bytes.len());
            break;
        }
        start += length;
    }
    let thumbnail = jpeg(&exif(&ExifOptions::default()));
    let container = box_of("CNTH", &[&box_of("CNDA", &[&thumbnail])]);
    bytes.extend(box_of("uuid", &[&METADATA_CONTAINER_IDENTIFIER, &container]));
    let length = u32::try_from(bytes.len() - start).unwrap();
    bytes[start..start + 4].copy_from_slice(&length.to_be_bytes());
    fs::write(input, bytes).unwrap();
}

#[test]
fn link_writes_calibrated_geometry_and_keeps_trim_out_separate_from_link_output() {
    let Some(tools) = ffmpeg_or_skip("link_writes_calibrated_geometry") else { return };
    let folder = TemporaryDirectory::new();
    let input = folder.file("source clip.mp4");
    let output = link_file_path(Path::new(&input));
    run_ffmpeg(&tools, &[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "color=size=3840x2160:rate=25",
        "-frames:v", "3", "-c:v", "libx264", "-preset", "ultrafast", &input,
    ]);
    assert_eq!(run(&["link", &input]), exit_codes::FAILED, "no lens model");
    assert!(!output.exists());
    insert_calibration(&input);
    let original = fs::read(&input).unwrap();
    assert_eq!(run(&["link", &input]), exit_codes::SUCCESS);
    let link = ClipLink::read(&output).unwrap();
    assert_eq!(link.check_recording(Path::new(&input)), RecordingCheck::Matches);
    assert_eq!(link.source().frame_count, Some(3));
    assert_eq!(link.output().layout, VideoOutputLayout::Stereo180);
    assert_eq!(link.output().eye_size, 2048);
    assert_eq!(link.settings().projection, ProjectionMode::Precise);
    let (request, _) = convert_command::build_request(
        &[input.as_str(), &folder.file("export.mp4"), "--out", "0.08", "--projection", "precise"],
        &CancellationToken::none(),
    ).unwrap();
    assert!(request.settings.trim.out.is_some());
    let mut expected = request.settings;
    expected.trim = doublefish_core::api::TrimRange::WHOLE_CLIP;
    assert_eq!(link.settings(), &expected);

    let backup = fs::read(&output).unwrap();
    assert_eq!(run(&["link", &input, "--no-swap"]), exit_codes::FAILED, "overwrite not requested");
    assert_eq!(fs::read(&output).unwrap(), backup);
    assert_eq!(run(&["link", &input, "--overwrite", "--no-swap", "--auto-horizon"]), exit_codes::SUCCESS);
    assert!(!ClipLink::read(&output).unwrap().settings().swap_eyes);

    let custom = folder.file("custom link.json");
    assert_eq!(run(&[
        "link", &input, "--out", &custom, "--layout", "3d-theater", "--theater-crop", "4:3",
        "--projection", "fast", "--horizon", "1,2,-3",
    ]), exit_codes::SUCCESS);
    let link = ClipLink::read(Path::new(&custom)).unwrap();
    assert_eq!(link.settings().projection, ProjectionMode::Precise);
    assert_eq!(link.settings().horizon.roll_degrees, -3.0);
    assert_eq!(link.output().layout, VideoOutputLayout::StereoTheater);
    assert_eq!(link.output().theater_crop, TheaterCrop::Standard);
    assert_eq!(link.output().eye_size, 1920);
    assert_eq!(fs::read(&input).unwrap(), original);
    assert_eq!(fs::read_dir(folder.path_text()).unwrap().count(), 3, "no staging files left behind");
}

fn recording(variable: &str, test: &str) -> Option<String> {
    let Some(path) = std::env::var(variable).ok().filter(|s| !s.is_empty()) else {
        println!("{test} skipped: {variable} names no clip.");
        return None;
    };
    assert!(Path::new(&path).is_file(), "{variable} must name a readable recording");
    ffmpeg_or_skip(test)?;
    Some(path)
}

fn check_recording(input: &str) -> ClipLink {
    let folder = TemporaryDirectory::new();
    let output = folder.file("link.json");
    assert_eq!(run(&["link", input, "--out", &output]), exit_codes::SUCCESS);
    let link = ClipLink::read(Path::new(&output)).unwrap();
    assert_eq!(link.check_recording(Path::new(input)), RecordingCheck::Matches);
    let (request, media) = convert_command::build_request(&[input, &folder.file("export.mp4")], &CancellationToken::none()).unwrap();
    assert_eq!(link.source().frame_count, recording_frame_count(&media));
    let expected = ClipLink::capture(
        &media, link.source().frame_count, &request.settings, request.layout, request.theater_crop, "Test"
    ).unwrap();
    assert_eq!(link.settings(), expected.settings());
    assert_eq!(link.output(), expected.output());
    link
}

#[test]
fn link_crm_matches_export_geometry() {
    if let Some(input) = recording("DOUBLEFISH_TEST_R5C_CLIP", "link_crm_matches_export_geometry") {
        check_recording(&input);
    }
}

#[test]
fn link_mp4_matches_export_geometry() {
    if let Some(input) = recording("DOUBLEFISH_TEST_R5C_MP4_CLIP", "link_mp4_matches_export_geometry") {
        check_recording(&input);
    }
}

#[cfg(feature = "full")]
#[test]
fn link_stabilization_covers_the_entire_mp4() {
    let Some(input) = recording("DOUBLEFISH_TEST_R5C_MP4_CLIP", "link_stabilization_covers_the_entire_mp4") else { return };
    let media = media_probe::probe(&input, &CancellationToken::none()).unwrap();
    if !automatic_stabilization::has_enough_footage(&media) {
        println!("link_stabilization_covers_the_entire_mp4 skipped: motion analysis needs more than ten seconds.");
        return;
    }
    let folder = TemporaryDirectory::new();
    let output = folder.file("stabilized.json");
    assert_eq!(run(&["link", &input, "--stabilize", "standard", "--out", &output]), exit_codes::SUCCESS);
    let link = ClipLink::read(Path::new(&output)).unwrap();
    let path = link.settings().stabilization.as_ref().unwrap();
    assert_eq!(path.first_source_frame(), 0);
    assert_eq!(link.source().frame_count, Some(i64::from(path.frame_count())));
    assert_eq!(recording_frame_count(&media), link.source().frame_count);
}
