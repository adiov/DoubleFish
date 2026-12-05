//! Port of the three `Describe.Settings` assertions of
//! `PreciseIntegrationUnitTests.InvertedR5CExchangesTheProjectionEyesAndOrientsBothPaths`
//! (tests/DoubleFish.Core.Tests/Remap/PreciseIntegrationUnitTests.cs); the rest of that test is in
//! `doublefish-core` (`remap/tests/precise_integration_unit_tests.rs`).
//!
//! Needs the cargo feature `full`: the test builds an EOS R5 C clip from a maker note
//! (`RawCameraProfile::from_maker_note`), which is `pub(crate)` in the engine.

#![cfg(feature = "full")]

use doublefish_core::api::{CalibrationSource, MediaInfo, ProjectionMode, Rational, Rotation, TheaterCrop, VideoOutputLayout};
use doublefish_core::calibration::raw_camera_profile::RawCameraProfile;
use doublefish_core::calibration::{calibrated_settings, factory_lens_defaults};
use doublefish_core::TimeSpan;

use crate::commands::describe;

const FRAME_WIDTH: i32 = 3840;
const FRAME_HEIGHT: i32 = 2160;

fn clip() -> MediaInfo {
    let mut clip = MediaInfo::default();
    clip.path = r"C:\clips\in.mp4".to_string();
    clip.width = FRAME_WIDTH;
    clip.height = FRAME_HEIGHT;
    clip.frame_rate = Rational::new(30000, 1001);
    clip.duration = TimeSpan::from_seconds(10.0);
    clip.video_codec = "hevc".to_string();
    clip.pixel_format = "yuv422p10le".to_string();
    clip.bit_depth = 10;
    clip.has_audio = false;
    clip
}

fn r5c_clip() -> MediaInfo {
    let mut note = [0_u8; 66];
    let directory: [u8; 34] = [
        73, 73, 42, 0, 8, 0, 0, 0, 2, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0x18, 0x02, 0, 0x40, 0x34, 0x40, 3, 0, 14, 0, 0, 0, 38, 0,
        0, 0,
    ];
    note[..directory.len()].copy_from_slice(&directory);
    let mut clip = clip();
    clip.path = "fixture.CRM".to_string();
    clip.width = 8192;
    clip.height = 4320;
    clip.bit_depth = 12;
    clip.video_codec = "crx".to_string();
    clip.pixel_format = "bayer_rggb16le".to_string();
    clip.raw_camera_profile = Some(RawCameraProfile::from_maker_note(&note).expect("an R5 C profile"));
    clip
}

#[test]
fn inverted_r5c_is_described_as_the_recorded_orientation() {
    for (codec, tilt, roll) in [
        ("crx", false, false),
        ("crx", true, false),
        ("crx", false, true),
        ("crx", true, true),
        ("h264", false, false),
        ("h264", true, true),
        ("hevc", false, false),
        ("hevc", true, true),
    ] {
        let clip = if codec == "crx" {
            r5c_clip()
        } else {
            let mut clip = clip();
            clip.video_codec = codec.to_string();
            clip
        };
        let mut factory = factory_lens_defaults::create_model(
            factory_lens_defaults::rf_52mm_dual_fisheye(),
            clip.width,
            clip.height,
            None,
            None,
        )
        .unwrap();
        factory.source = CalibrationSource::ClipMetadata;
        factory.camera_roll_degrees = Some(175.0);
        factory.camera_tilt_degrees = Some(13.3);
        factory.is_eos_r5c = codec != "crx";
        let settings = calibrated_settings::create(&clip, &factory, ProjectionMode::Precise).unwrap();
        let manual = Rotation::new(5.3, 3.2, -1.1);
        let changes = settings.with_recorded_horizon(Some(&clip), &manual, tilt, roll, None);
        assert!(settings.swap_eyes);

        let contains = |lines: Vec<String>, expected: &str| {
            assert!(lines.iter().any(|line| line == expected), "{codec} {tilt} {roll}: {lines:?}");
        };
        contains(
            describe::settings_with_defaults(&changes),
            "eye order:    recorded 180° orientation (the left half of the source is the viewer's left eye)",
        );
        let mut not_swapped = changes.clone();
        not_swapped.swap_eyes = false;
        contains(
            describe::settings_with_defaults(&not_swapped),
            "eye order:    recorded 180° orientation (the left half of the source is the viewer's right eye)",
        );
        contains(
            describe::settings(&changes, VideoOutputLayout::StereoTheater, TheaterCrop::Wide, None),
            "eye order:    swapped (the left half of the source is the viewer's right eye)",
        );
    }
}
