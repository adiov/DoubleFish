//! Port of tests/DoubleFish.Core.Tests/Calibration/ClipCalibrationTests.cs.
//!
//! The whole path from a clip file to a calibration result, on synthetic clip files built in the
//! test: the fallback order, the remarks, and the promise that odd or damaged metadata never
//! fails.

use std::f64::consts::PI;
use std::io::{Cursor, Read, Seek, SeekFrom};

use super::synthetic_clip::{
    self, box_of, concat, BlockValues, ExifOptions, ANGLE_TOLERANCE_DEGREES, CAMERA_NAME, FRAME_HEIGHT, FRAME_WIDTH,
    LENS_NAME_39, METADATA_CONTAINER_IDENTIFIER,
};
use crate::api::{CalibrationSource, ClipCalibrationResult, MediaInfo, ViewerEye};
use crate::calibration::camera_exif_facts::CameraExifFacts;
use crate::calibration::clip_calibration::{self, RecordedLensLayout};
use crate::calibration::{clip_thumbnail_reader, jpeg_exif_locator, Error};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::support::cmath;
use crate::support::test_support::{assert_equal_precision, ScratchFolder};
use crate::{CancellationToken, CancellationTokenSource};

/// The C# test class: a folder of its own for the clip files of one test, deleted afterwards.
struct ClipFolder {
    folder: ScratchFolder,
    clip_count: u32,
}

impl ClipFolder {
    fn new(test_name: &str) -> ClipFolder {
        ClipFolder { folder: ScratchFolder::new(test_name), clip_count: 0 }
    }

    fn path_of(&self, file_name: &str) -> String {
        self.folder.path_text_of(file_name)
    }

    /// `ReadAsync(clipBytes, width, height)`: writes the bytes to a new file and reads its calibration.
    fn read(&mut self, clip_bytes: &[u8], width: i32, height: i32) -> ClipCalibrationResult {
        self.clip_count += 1;
        let path = self.path_of(&format!("clip-{}.mp4", self.clip_count));
        std::fs::write(&path, clip_bytes).unwrap();
        clip_calibration::read(&path, &synthetic_clip::info(&path, width, height), &CancellationToken::none()).unwrap()
    }

    /// `ReadAsync(clipBytes)` with the default frame size.
    fn read_default(&mut self, clip_bytes: &[u8]) -> ClipCalibrationResult {
        self.read(clip_bytes, FRAME_WIDTH, FRAME_HEIGHT)
    }
}

fn default_exif() -> Vec<u8> {
    synthetic_clip::exif(&ExifOptions::default())
}

fn clip_info(path: &str) -> MediaInfo {
    synthetic_clip::info(path, FRAME_WIDTH, FRAME_HEIGHT)
}

fn any_note_contains(result: &ClipCalibrationResult, part: &str) -> bool {
    result.notes.iter().any(|note| note.contains(part))
}

#[test]
fn recorded_lens_layout_uses_only_the_capture_metadata() {
    let folder = ClipFolder::new("recorded_lens_layout");
    for (extension, lens_name, include_lens_block, expected) in [
        (".jpg", Some("RF7-14mm F2.8-3.5 L FISHEYE STM"), false, RecordedLensLayout::Single),
        (".mp4", Some("RF7-14mm F2.8-3.5 L FISHEYE STM"), false, RecordedLensLayout::Single),
        (".mp4", Some("RF-S7.8mm F4 STM DUAL"), false, RecordedLensLayout::Dual),
        (".jpg", Some("RF5.2mm F2.8 L DUAL FISHEYE"), false, RecordedLensLayout::Dual),
        (".mp4", Some(LENS_NAME_39), true, RecordedLensLayout::Dual),
        (".mp4", None, true, RecordedLensLayout::Dual),
        (".jpg", Some("RF24-70mm F2.8 L IS USM"), false, RecordedLensLayout::Unknown),
        (".mp4", None, false, RecordedLensLayout::Unknown),
    ] {
        let jpeg = synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions {
            lens_name: lens_name.map(str::to_string),
            include_lens_data_block: include_lens_block,
            include_sensor_area: false,
            ..ExifOptions::default()
        }));
        let path = folder.path_of(&format!("lens-layout{extension}"));
        std::fs::write(&path, if extension == ".jpg" { jpeg } else { synthetic_clip::mp4(&jpeg) }).unwrap();

        assert_eq!(
            expected,
            clip_calibration::read_recorded_lens_layout(&path, &CancellationToken::none()).unwrap(),
            "{extension} {lens_name:?} {include_lens_block}"
        );
    }
}

#[test]
fn recorded_lens_layout_honors_cancellation_before_opening_the_source() {
    let folder = ClipFolder::new("recorded_lens_layout_cancellation");
    let path = folder.path_of("missing.mp4");
    let cancelled = CancellationTokenSource::new();
    cancelled.cancel();

    assert!(matches!(clip_calibration::read_recorded_lens_layout(&path, &cancelled.token()), Err(Error::Cancelled)));
}

#[test]
fn jpeg_header_limit_stops_before_reading_an_oversize_exif_segment() {
    let jpeg = synthetic_clip::jpeg(&default_exif());
    let mut header = Cursor::new(jpeg);
    header.set_position(2);

    let limited = jpeg_exif_locator::read_exif_after_start(&mut header, &CancellationToken::none(), 16).unwrap();
    assert!(limited.is_empty());
    assert_eq!(6, header.position());

    header.set_position(2);
    let complete = jpeg_exif_locator::read_exif_after_start(&mut header, &CancellationToken::none(), i64::MAX).unwrap();
    assert!(!complete.is_empty());
}

#[test]
fn rf_714mm_uses_recorded_sensor_area_and_measured_single_fisheye_projection() {
    let facts = CameraExifFacts {
        lens_name: Some("RF7-14mm F2.8-3.5 L FISHEYE STM".to_string()),
        focal_length_millimetres: Some(7.0),
        sensor_area_tag_items: Some(vec![40, 0, 36_044_800, 24_041_600, 1, 3569]),
        ..CameraExifFacts::default()
    };
    let result = clip_calibration::resolve(Some(&facts), 8192, 5464, &mut Vec::new());
    let model = result.model.expect("a lens model");
    assert_eq!(CalibrationSource::LensDefault, result.source);
    assert!(model.is_single_fisheye);
    assert_eq!(model.left_eye, model.right_eye);
    assert_equal_precision(36.0448, model.sensor_width_millimetres, 6);
    assert_equal_precision(4096.0 + 10.43357606 / 0.0044, model.project_to_source(ViewerEye::Left, 90.0, 0.0).x_pixels, 4);
    assert_equal_precision(
        2732.0 - 10.96499350 / 0.0044,
        model
            .project_lens_direction_to_source(ViewerEye::Left, 0.0, cmath::sin(95.0 * PI / 180.0), cmath::cos(95.0 * PI / 180.0))
            .y_pixels,
        4,
    );

    // TODO(port): needs remap: the part of Rf714mmUsesRecordedSensorAreaAndMeasuredSingleFisheyeProjection
    // that locates the theater origin (`new RemapEyeMapper(new RemapEyeRequest { LensModel = model,
    // Eye = ViewerEye.Left, OutputEyeSizePixels = 1920 })`, `new TheaterGeometry(1920, 1080,
    // circular: false, model.LensName).Locate(mapper, 0, 0)`, expected 2630.396001545 and
    // 1907.597750869 for `XPixelIndex + 0.5` and `YPixelIndex + 0.5`, 6 decimals).

    assert!(clip_calibration::resolve(Some(&facts), 8192, 4320, &mut Vec::new()).model.is_none());
    let without_sensor_area = CameraExifFacts { sensor_area_tag_items: None, ..facts.clone() };
    assert!(clip_calibration::resolve(Some(&without_sensor_area), 8192, 5464, &mut Vec::new()).model.is_none());
}

#[test]
fn clip_with_lens_data_gives_this_units_calibration() {
    let mut folder = ClipFolder::new("clip_with_lens_data");
    let result = folder.read_default(&synthetic_clip::mp4_with_default_lens_data());

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert!(result.notes.is_empty());
    assert_eq!(Some(LENS_NAME_39), result.lens_name.as_deref());
    assert_eq!(Some(CAMERA_NAME), result.camera_model_name.as_deref());

    let model = result.model.unwrap();
    assert_eq!(CalibrationSource::ClipMetadata, model.source);
    assert_eq!(LENS_NAME_39, model.lens_name);
    assert!(!model.is_eos_r5c);
    assert_eq!(140.0, model.fov_degrees);
    assert_eq!(3840, model.frame_width_pixels);
    assert_eq!(2160, model.frame_height_pixels);
    assert_equal_precision(22.32, model.sensor_width_millimetres, 9);
    assert_equal_precision(12.55128, model.sensor_height_millimetres, 9);
    assert_equal_precision(60.0, model.baseline_millimetres, 9);
    assert!(model.left_eye_is_right_half_of_frame);
    assert_equal_precision(-0.2, model.camera_roll_degrees.unwrap(), 9);
    assert_equal_precision(0.0, model.camera_tilt_degrees.unwrap(), 9);

    // Hand computation. Pixel pitch = 22 320 000 nm / 3840 = 5812.5 nm.
    // Left eye:  x = (11 160 000 + 5 900 000 - 275 549) / 5812.5 = 2887.6475
    //            y = ( 6 275 640 -         0 - 139 289) / 5812.5 = 1055.7163
    // Right eye: x = (11 160 000 - 5 900 000 -  13 361) / 5812.5 =  902.6476
    //            y = ( 6 275 640 -         0 +  59 532) / 5812.5 = 1089.9221
    // Radius at 90 degrees = 9 431 080 x 90 / 140 / 5812.5 = 1043.0688
    assert_equal_precision(2887.64748, model.left_eye.center_x_pixels, 3);
    assert_equal_precision(1055.7163, model.left_eye.center_y_pixels, 3);
    assert_equal_precision(902.6476, model.right_eye.center_x_pixels, 3);
    assert_equal_precision(1089.9221, model.right_eye.center_y_pixels, 3);
    assert_equal_precision(1043.0688, model.left_eye.radius_90_pixels, 3);
    assert_eq!(model.left_eye.radius_90_pixels, model.right_eye.radius_90_pixels);

    // Magnification: raw / 16384.
    assert_equal_precision(16805.0 / 16384.0, model.left_eye.magnify_horizontal, 12);
    assert_equal_precision(16813.0 / 16384.0, model.left_eye.magnify_vertical, 12);
    assert_equal_precision(16768.0 / 16384.0, model.right_eye.magnify_horizontal, 12);

    // Angles: yaw = -lambda, pitch = +psi, roll = +roll (thousandths of a degree in the block).
    synthetic_clip::assert_near(-0.003, model.left_eye.yaw_degrees, ANGLE_TOLERANCE_DEGREES);
    synthetic_clip::assert_near(0.304, model.left_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
    synthetic_clip::assert_near(-0.093, model.left_eye.roll_degrees, ANGLE_TOLERANCE_DEGREES);
    synthetic_clip::assert_near(0.079, model.right_eye.yaw_degrees, ANGLE_TOLERANCE_DEGREES);
    synthetic_clip::assert_near(0.502, model.right_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
    synthetic_clip::assert_near(-0.082, model.right_eye.roll_degrees, ANGLE_TOLERANCE_DEGREES);
}

#[test]
fn recorded_body_profile_requires_matching_name_and_clip_calibration() {
    for (camera_name, include_lens_block, expected) in
        [("Canon EOS R5 C", true, true), ("Canon EOS R5", true, false), ("Canon EOS R5 C", false, false)]
    {
        let jpeg = synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions {
            include_lens_data_block: include_lens_block,
            ..ExifOptions::default()
        }));
        let facts = CameraExifFacts {
            camera_model_name: Some(camera_name.to_string()),
            ..CameraExifFacts::try_read_from_jpeg(&jpeg, &mut Vec::new()).unwrap()
        };
        let calibration = clip_calibration::resolve(Some(&facts), FRAME_WIDTH, FRAME_HEIGHT, &mut Vec::new());

        let model = calibration.model.expect("a lens model");
        assert_eq!(expected, model.is_eos_r5c, "{camera_name} {include_lens_block}");
        assert_eq!(expected, model.scale_to(FRAME_WIDTH / 2, FRAME_HEIGHT / 2).unwrap().is_eos_r5c);
    }
}

#[test]
fn standalone_jpeg_reads_calibration_after_other_application_segments() {
    let folder = ClipFolder::new("standalone_jpeg");
    let jpeg = synthetic_clip::jpeg(&default_exif());
    let path = folder.path_of("photo.JPG");
    let prefix = [0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff];
    std::fs::write(&path, concat(&[&prefix, &jpeg[2..]])).unwrap();

    let result = clip_calibration::read(
        &path,
        &MediaInfo { is_still_image: true, ..clip_info(&path) },
        &CancellationToken::none(),
    )
    .unwrap();

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert_eq!(Some(LENS_NAME_39), result.lens_name.as_deref());
    assert!(result.notes.is_empty());
}

#[test]
fn model_follows_the_frame_size_of_the_clip() {
    // The same sensor area recorded at half the pixel count: everything in pixels halves.
    let mut folder = ClipFolder::new("model_follows_the_frame_size");
    let result = folder.read(&synthetic_clip::mp4_with_default_lens_data(), 1920, 1080);

    let model = result.model.unwrap();
    assert_equal_precision(2887.64748 / 2.0, model.left_eye.center_x_pixels, 3);
    assert_equal_precision(1043.0688 / 2.0, model.left_eye.radius_90_pixels, 3);
}

#[test]
fn big_endian_exif_is_read_the_same() {
    let mut folder = ClipFolder::new("big_endian_exif");
    let exif = synthetic_clip::exif(&ExifOptions { little_endian: false, ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert_equal_precision(2887.64748, result.model.unwrap().left_eye.center_x_pixels, 3);
}

#[test]
fn thumbnail_under_user_data_is_found_too() {
    let mut folder = ClipFolder::new("thumbnail_under_user_data");
    let clip = concat(&[
        &box_of("ftyp", &[&[0; 8]]),
        &box_of("mdat", &[&[0; 32]]),
        &box_of(
            "moov",
            &[
                &box_of("mvhd", &[&[0; 100]]),
                &box_of("uuid", &[&[0; 16], &box_of("CNTH", &[&[0; 4]])]), // some other vendor's box
                &box_of("udta", &[&box_of("CNTH", &[&box_of("CNDA", &[&synthetic_clip::jpeg(&default_exif())])])]),
            ],
        ),
    ]);

    let result = folder.read_default(&clip);

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
}

#[test]
fn log3_profile_is_read_only_from_the_camera_movie_options() {
    for (version, profile, maker_container, expected) in
        [(1_u32, 3_u32, true, true), (1, 2, true, false), (2, 3, true, false), (1, 3, false, false)]
    {
        let payload = concat(&[&version.to_be_bytes(), &profile.to_be_bytes()]);
        let identifier = if maker_container { METADATA_CONTAINER_IDENTIFIER } else { [0; 16] };
        let movie = box_of("moov", &[&box_of("uuid", &[&identifier, &box_of("CNOP", &[&box_of("CNLG", &[&payload])])])]);
        let mut input = Cursor::new(movie);

        assert_eq!(
            expected,
            clip_thumbnail_reader::has_canon_log3_profile(&mut input, &CancellationToken::none(), false).unwrap(),
            "{version} {profile} {maker_container}"
        );
    }
}

#[test]
fn xfvc_log3_profile_requires_the_measured_brand_and_gamut_option() {
    for (is_xfvc, gamut, expected) in [(true, 1_u32, true), (true, 0, false), (true, 2, false), (false, 1, false)] {
        let brand: [u8; 8] = if is_xfvc { *b"XFVC\0\0\0\x01" } else { *b"mp42\0\0\0\x01" };
        let mut option = [0_u8, 0, 0, 1, 0, 0, 0, 0];
        option[4..].copy_from_slice(&gamut.to_be_bytes());
        let clip = concat(&[
            &box_of("ftyp", &[&brand]),
            &box_of(
                "moov",
                &[&box_of(
                    "uuid",
                    &[
                        &METADATA_CONTAINER_IDENTIFIER,
                        &box_of("CNOP", &[&box_of("CNLG", &[&[0, 0, 0, 1, 0, 0, 0, 3]]), &box_of("CNLC", &[&option])]),
                    ],
                )],
            ),
        ]);
        let mut input = Cursor::new(clip);

        assert_eq!(
            (true, gamut == 1, None),
            clip_thumbnail_reader::read_canon_log3_profile(&mut input, &CancellationToken::none(), false, false).unwrap(),
            "{is_xfvc} {gamut}"
        );
        assert_eq!(
            expected,
            clip_thumbnail_reader::has_canon_log3_profile(&mut input, &CancellationToken::none(), true).unwrap(),
            "{is_xfvc} {gamut}"
        );
    }
}

#[test]
fn full_range_log3_alternate_gamut_uses_one_matching_video_sample_description() {
    for (primaries, transfer, matrix, full_range, cinema_gamut, second_video_track, expected) in [
        (1_u8, 2_u8, 1_u8, true, false, false, Some("Bt709")),
        (9, 2, 9, true, false, false, Some("Bt2020")),
        (9, 2, 1, true, false, false, None),
        (9, 2, 2, true, false, false, None),
        (9, 16, 9, true, false, false, None),
        (9, 2, 9, false, false, false, None),
        (9, 2, 9, true, true, false, None),
        (9, 2, 9, true, false, true, None),
    ] {
        let color = concat(&[b"nclx", &[0, primaries, 0, transfer, 0, matrix, if full_range { 0x80 } else { 0 }]]);
        let video = box_of(
            "trak",
            &[&box_of(
                "mdia",
                &[
                    &box_of("hdlr", &[&[0; 8], b"vide"]),
                    &box_of(
                        "minf",
                        &[&box_of(
                            "stbl",
                            &[&box_of(
                                "stsd",
                                &[&[0, 0, 0, 0, 0, 0, 0, 1], &box_of("hvc1", &[&[0; 78], &box_of("colr", &[&color])])],
                            )],
                        )],
                    ),
                ],
            )],
        );
        let gamut_option: [u8; 8] = if cinema_gamut { [0, 0, 0, 1, 0, 0, 0, 1] } else { [0; 8] };
        let options = box_of(
            "uuid",
            &[
                &METADATA_CONTAINER_IDENTIFIER,
                &box_of("CNOP", &[&box_of("CNLG", &[&[0, 0, 0, 1, 0, 0, 0, 3]]), &box_of("CNLC", &[&gamut_option])]),
            ],
        );
        let audio = box_of("trak", &[&box_of("mdia", &[&box_of("hdlr", &[&[0; 8], b"soun"])])]);
        let second_video: &[u8] = if second_video_track { &video } else { &[] };
        let clip = box_of("moov", &[&options, &audio, &video, second_video]);
        let mut input = Cursor::new(clip);

        let (has_log3, has_cinema_gamut, mp4_gamut) =
            clip_thumbnail_reader::read_canon_log3_profile(&mut input, &CancellationToken::none(), false, true).unwrap();

        let case = format!("{primaries} {transfer} {matrix} {full_range} {cinema_gamut} {second_video_track}");
        assert!(has_log3, "{case}");
        assert_eq!(cinema_gamut, has_cinema_gamut, "{case}");
        assert_eq!(expected.map(str::to_string), mp4_gamut.map(|gamut| format!("{gamut:?}")), "{case}");
    }
}

#[test]
fn invalid_lens_data_falls_back_to_the_lens_design_and_says_so() {
    let mut folder = ClipFolder::new("invalid_lens_data");
    let bad_block = synthetic_clip::lens_data_block(&BlockValues { left_x0: 2_000_000, ..BlockValues::default() });
    let exif = synthetic_clip::exif(&ExifOptions { lens_data_block: Some(bad_block), ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::LensDefault, result.source);
    assert!(any_note_contains(&result, "failed validation"));
    assert!(any_note_contains(&result, "built-in design values for RF-S3.9mm"));

    // Design centres: (11 160 000 +/- 5 900 000) / 5812.5 and 6 275 640 / 5812.5; the sensor area still comes from the clip.
    let model = result.model.unwrap();
    assert_eq!(CalibrationSource::LensDefault, model.source);
    assert_equal_precision(2935.0538, model.left_eye.center_x_pixels, 3);
    assert_equal_precision(904.9462, model.right_eye.center_x_pixels, 3);
    assert_equal_precision(1079.68, model.left_eye.center_y_pixels, 3);
    assert_eq!(1.0, model.left_eye.magnify_horizontal);
    assert_eq!(0.0, model.left_eye.pitch_degrees);
    assert_equal_precision(-0.2, model.camera_roll_degrees.unwrap(), 9);
}

#[test]
fn missing_lens_data_with_known_lens_falls_back_to_the_lens_design() {
    let mut folder = ClipFolder::new("missing_lens_data");
    let exif = synthetic_clip::exif(&ExifOptions { include_lens_data_block: false, ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::LensDefault, result.source);
    assert!(any_note_contains(&result, "no lens data block"));
    assert!(result.model.is_some());
}

#[test]
fn missing_sensor_area_with_known_lens_assumes_a_full_width_recording_and_says_so() {
    let mut folder = ClipFolder::new("missing_sensor_area");
    let exif = synthetic_clip::exif(&ExifOptions { include_sensor_area: false, ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert!(any_note_contains(&result, "full-width recording (22.32 mm)"));
    let model = result.model.unwrap();
    assert_equal_precision(22.32, model.sensor_width_millimetres, 9);
    assert_equal_precision(22.32 * 2160.0 / 3840.0, model.sensor_height_millimetres, 9);
    assert!(model.camera_roll_degrees.is_none());
}

#[test]
fn unknown_lens_without_lens_data_gives_none_but_keeps_the_names() {
    let mut folder = ClipFolder::new("unknown_lens_without_lens_data");
    let exif = synthetic_clip::exif(&ExifOptions {
        lens_name: Some("Some 50mm F1.8".to_string()),
        include_lens_data_block: false,
        ..ExifOptions::default()
    });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::None, result.source);
    assert!(result.model.is_none());
    assert_eq!(Some("Some 50mm F1.8"), result.lens_name.as_deref());
    assert_eq!(Some(CAMERA_NAME), result.camera_model_name.as_deref());
    assert!(any_note_contains(&result, "Some 50mm F1.8"));
}

#[test]
fn unknown_lens_with_valid_lens_data_still_uses_the_lens_data() {
    let mut folder = ClipFolder::new("unknown_lens_with_valid_lens_data");
    let exif = synthetic_clip::exif(&ExifOptions { lens_name: None, ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert!(result.lens_name.is_none());
    assert_equal_precision(2887.64748, result.model.unwrap().left_eye.center_x_pixels, 3);
}

#[test]
fn lens_data_that_does_not_fit_the_frame_is_not_used() {
    // A sensor area of 2 x 1.125 mm (the frame's 16:9 shape) cannot contain circles 5.9 mm off centre.
    let mut folder = ClipFolder::new("lens_data_that_does_not_fit");
    let tiny_sensor = vec![40, 0, 2_000_000, 1_125_000, 0, 0];
    let exif = synthetic_clip::exif(&ExifOptions { sensor_area_items: Some(tiny_sensor), ..ExifOptions::default() });
    let result = folder.read_default(&synthetic_clip::mp4(&synthetic_clip::jpeg(&exif)));

    assert_eq!(CalibrationSource::None, result.source);
    assert!(result.model.is_none());
    assert!(any_note_contains(&result, "outside the frame"));
}

#[test]
fn clips_without_camera_metadata_give_none() {
    let mut folder = ClipFolder::new("clips_without_camera_metadata");
    let no_container = concat(&[
        &box_of("ftyp", &[&[0; 8]]),
        &box_of("moov", &[&box_of("mvhd", &[&[0; 100]])]),
        &box_of("mdat", &[&[0; 64]]),
    ]);
    let no_movie = concat(&[&box_of("ftyp", &[&[0; 8]]), &box_of("mdat", &[&[0; 64]])]);
    let empty_thumbnail_container =
        box_of("moov", &[&box_of("uuid", &[&METADATA_CONTAINER_IDENTIFIER, &box_of("CNTH", &[])])]);
    let thumbnail_is_not_a_jpeg = synthetic_clip::mp4(&[1, 2, 3, 4, 5]);

    for clip in [no_container, no_movie, empty_thumbnail_container, thumbnail_is_not_a_jpeg, Vec::new()] {
        let result = folder.read_default(&clip);
        assert_eq!(CalibrationSource::None, result.source);
        assert!(result.model.is_none());
        assert!(!result.notes.is_empty());
    }
}

#[test]
fn damaged_files_never_throw() {
    let mut folder = ClipFolder::new("damaged_files");
    let good = synthetic_clip::mp4_with_default_lens_data();

    // Cut the file at many positions: any prefix must give a result, not an exception.
    // (In memory, so that a few thousand cuts stay fast.)
    for length in (0..good.len()).step_by(3) {
        let mut truncated = Cursor::new(&good[..length]);
        let mut notes = Vec::new();
        let thumbnail = clip_thumbnail_reader::try_read(&mut truncated, &mut notes, &CancellationToken::none()).unwrap();
        if thumbnail.is_none() {
            assert!(!notes.is_empty());
        }
    }

    // Cut the Exif data at many positions and overwrite random bytes of it
    // (fixed seed, so a failure can be repeated): the readers must cope,
    // and anything short of the clip's own data must come with a remark.
    let exif = default_exif();
    let mut random = DotNetRandom::new(12345);
    for round in 0..3000 {
        let mut damaged =
            if round % 2 == 0 { exif[..random.next_below(exif.len() as i32) as usize].to_vec() } else { exif.clone() };
        let mut hit = 0;
        while hit < 4 && !damaged.is_empty() {
            // The C# evaluates the position before the value.
            let position = random.next_below(damaged.len() as i32) as usize;
            damaged[position] = random.next_below(256) as u8;
            hit += 1;
        }

        let mut notes = Vec::new();
        let facts = CameraExifFacts::try_read_from_jpeg(&synthetic_clip::jpeg(&damaged), &mut notes);
        let result = clip_calibration::resolve(facts.as_ref(), FRAME_WIDTH, FRAME_HEIGHT, &mut notes);
        if result.source != CalibrationSource::ClipMetadata {
            assert!(!result.notes.is_empty());
        }
    }

    // Not an MP4 at all.
    let text = folder.read_default(b"This is a text file, not a video. It is long enough to hold a header.");
    assert_eq!(CalibrationSource::None, text.source);

    // A box that claims to be larger than the file.
    let mut absurd_size = good.clone();
    absurd_size[16..20].copy_from_slice(&0xFFFF_FFF0_u32.to_be_bytes()); // size field of moov (after the 16-byte ftyp)
    let absurd = folder.read_default(&absurd_size);
    assert_eq!(CalibrationSource::None, absurd.source);
    assert!(any_note_contains(&absurd, "damaged"));

    // A 64-bit size that is impossible.
    let impossible_large_size = concat(&[&[0, 0, 0, 1], b"moov", &[0xFF; 8], &[0; 32]]);
    assert_eq!(CalibrationSource::None, folder.read_default(&impossible_large_size).source);

    // A box size smaller than its own header (would loop forever if followed).
    let zero_progress = concat(&[&[0, 0, 0, 4], b"free", &good]);
    assert_eq!(CalibrationSource::None, folder.read_default(&zero_progress).source);
}

#[test]
fn thumbnail_larger_than_the_limit_is_not_loaded() {
    let huge_thumbnail = vec![0_u8; clip_thumbnail_reader::MAX_THUMBNAIL_SIZE_BYTES as usize + 1];
    let mut stream = Cursor::new(synthetic_clip::mp4(&huge_thumbnail));
    let mut notes = Vec::new();

    let thumbnail = clip_thumbnail_reader::try_read(&mut stream, &mut notes, &CancellationToken::none()).unwrap();

    assert!(thumbnail.is_none());
    assert!(notes.iter().any(|note| note.contains("more than")));
}

#[test]
fn only_headers_and_the_thumbnail_are_read() {
    // A stream that counts what is read from it, standing in for a file of many gigabytes.
    let clip = concat(&[
        &box_of("ftyp", &[&[0; 8]]),
        &box_of("mdat", &[&vec![0_u8; 4_000_000]]),
        &synthetic_clip::mp4_with_default_lens_data()[16..],
    ]);
    let mut stream = CountingStream::new(clip);

    let thumbnail = clip_thumbnail_reader::try_read(&mut stream, &mut Vec::new(), &CancellationToken::none()).unwrap();

    let thumbnail = thumbnail.expect("a thumbnail");
    assert!(stream.bytes_read < thumbnail.len() as u64 + 1024, "Read {} bytes.", stream.bytes_read);
}

#[test]
fn missing_file_is_an_io_error() {
    let folder = ClipFolder::new("missing_file");
    let path = folder.path_of("does-not-exist.mp4");
    let result = clip_calibration::read(&path, &clip_info(&path), &CancellationToken::none());

    // `FileNotFoundException` in the C#.
    assert!(matches!(result, Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound));
}

#[test]
fn cancellation_is_reported() {
    let folder = ClipFolder::new("cancellation");
    let path = folder.path_of("cancelled.mp4");
    std::fs::write(&path, synthetic_clip::mp4_with_default_lens_data()).unwrap();
    let cancelled = CancellationTokenSource::new();
    cancelled.cancel();

    assert!(matches!(clip_calibration::read(&path, &clip_info(&path), &cancelled.token()), Err(Error::Cancelled)));
}

#[test]
fn unknown_frame_size_gives_none() {
    let mut notes = Vec::new();
    let facts = CameraExifFacts::try_read_from_jpeg(&synthetic_clip::jpeg(&default_exif()), &mut notes).unwrap();

    let result = clip_calibration::resolve(Some(&facts), 0, 0, &mut notes);

    assert_eq!(CalibrationSource::None, result.source);
    assert_eq!(Some(LENS_NAME_39), result.lens_name.as_deref());
}

/// A read-only memory stream that adds up how many bytes were read.
struct CountingStream {
    content: Cursor<Vec<u8>>,
    bytes_read: u64,
}

impl CountingStream {
    fn new(content: Vec<u8>) -> CountingStream {
        CountingStream { content: Cursor::new(content), bytes_read: 0 }
    }
}

impl Read for CountingStream {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = self.content.read(buffer)?;
        self.bytes_read += read as u64;
        Ok(read)
    }
}

impl Seek for CountingStream {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.content.seek(position)
    }
}
