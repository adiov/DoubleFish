//! Port of the Remap part of tests/DoubleFish.Core.Tests/Remap/PreciseIntegrationUnitTests.cs:
//! `PreciseRemapRequests`, `Rgb24PreviewMap` and `RemapPlanCache`.
//!
//! Not ported here, because they test other folders that are not ported yet: the three
//! `Describe.Settings` assertions of `InvertedR5CExchangesTheProjectionEyesAndOrientsBothPaths`
//! (Cli), `DecodeSize_*`, `PreviewDecodeCommand_*`, `AvcPreviewFiltersTheFullCalibratedRasterBeforeReduction` and
//! `PlanarSixteenBitRgb_*` (FFmpeg: `PreciseDecodeSize`, `PrecisePreview`), and the three `Png_*`
//! tests (Imaging).

use std::sync::Arc;

use super::remap_test_support::{calibrated_settings, design_39mm, design_52mm};
use crate::api::{
    CalibrationSource, ConversionSettings, EyeCalibration, FactoryLensModel, LensMaskMode, MediaInfo, ProjectionMode, Rational,
    Rotation, ViewerEye,
};
use crate::calibration::factory_lens_defaults;
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::remap::remap_eye_mapper::RemapEyeMapper;
use crate::support::test_support::assert_equal_precision;
use crate::remap::precise_remap_requests;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_mask::{self, RemapMaskMode};
use crate::remap::remap_plan_cache::RemapPlanCache;
use crate::remap::rgb24_preview_map;
use crate::remap::Error;
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

const FRAME_WIDTH: i32 = 3840;
const FRAME_HEIGHT: i32 = 2160;

fn clip() -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\in.mp4".to_string(),
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn precise_settings() -> ConversionSettings {
    calibrated_settings(&clip(), &design_39mm(), ProjectionMode::Precise)
}

fn wide_settings(lens_mask: LensMaskMode) -> ConversionSettings {
    let clip = MediaInfo { width: 8192, height: 4320, ..clip() };
    ConversionSettings { lens_mask, ..calibrated_settings(&clip, &design_52mm(), ProjectionMode::Precise) }
}

fn create(settings: &ConversionSettings, eye_size: i32, width: i32, height: i32) -> Vec<RemapEyeRequest> {
    precise_remap_requests::create(settings, eye_size, width, height, None, None, true).unwrap()
}

fn none() -> CancellationToken {
    CancellationToken::none()
}

#[test]
fn inverted_r5c_exchanges_the_projection_eyes_and_orients_both_paths() {
    for (codec, tilt, roll, pitch, bank) in [
        ("crx", false, false, 0.0, 0.0),
        ("crx", true, false, 13.3, 0.0),
        ("crx", false, true, 0.0, 5.0),
        ("crx", true, true, 13.3, 5.0),
        ("h264", false, false, 0.0, 0.0),
        ("h264", true, true, 13.3, 5.0),
        ("hevc", false, false, 0.0, 0.0),
        ("hevc", true, true, 13.3, 5.0),
    ] {
        let clip = if codec == "crx" { r5c_clip() } else { MediaInfo { video_codec: codec.to_string(), ..clip() } };
        let factory = FactoryLensModel {
            source: CalibrationSource::ClipMetadata,
            camera_roll_degrees: Some(175.0),
            camera_tilt_degrees: Some(13.3),
            is_eos_r5c: codec != "crx",
            ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), clip.width, clip.height, None, None)
                .unwrap()
        };
        let settings = calibrated_settings(&clip, &factory, ProjectionMode::Precise);
        let manual = Rotation::new(5.3, 3.2, -1.1);
        let picture = Rotation::new(1.0, 2.0, 3.0);
        let mask = Rotation::new(-1.0, -2.0, -3.0);
        let changes = settings.with_recorded_horizon(Some(&clip), &manual, tilt, roll, None);
        let automatic = settings.with_auto_horizon_for(&clip, tilt, roll);
        assert_eq!(settings.get_lens_model_with_edits(), changes.get_lens_model_with_edits());
        assert_eq!(manual, changes.horizon);
        let orientation = automatic.recorded_equirectangular_orientation.expect("a recorded orientation");
        assert!(orientation.reflect_output);
        assert_equal_precision(pitch, orientation.levelling.pitch_degrees, 11);
        assert_equal_precision(bank, orientation.levelling.roll_degrees, 11);
        assert!(settings.swap_eyes);
        // The three `Describe.Settings` assertions of the C# belong to the Cli, which is not ported.
        if codec != "crx" {
            assert!(!settings.can_apply_recorded_orientation(Some(&MediaInfo { path: "fixture.mov".to_string(), ..clip.clone() })));
            let other_camera = ConversionSettings {
                lens_model: Some(FactoryLensModel { is_eos_r5c: false, ..factory.clone() }),
                ..settings.clone()
            };
            assert!(!other_camera.can_apply_recorded_orientation(Some(&clip)));
            let fast = ConversionSettings { projection: ProjectionMode::Fast, ..settings.clone() };
            assert!(!fast.can_apply_recorded_orientation(Some(&clip)));
        }

        const SIDE: i32 = 256;
        let reflected =
            precise_remap_requests::create(&changes, SIDE, clip.width, clip.height, Some(picture), Some(mask), true)
                .unwrap()
                .remove(0);
        let normal =
            precise_remap_requests::create(&changes, SIDE, clip.width, clip.height, Some(picture), Some(mask), false)
                .unwrap()
                .remove(0);
        assert_eq!(ViewerEye::Left, reflected.eye);
        assert_eq!(ViewerEye::Right, reflected.source_eye());
        assert_eq!(ViewerEye::Left, normal.source_eye());
        assert_eq!(manual, normal.horizon);
        assert_eq!(picture, reflected.stabilization);
        assert_eq!(mask, reflected.mask_stabilization);

        let projector = RemapEyeMapper::new(&reflected).unwrap();
        let rotated =
            RemapEyeMapper::new(&RemapEyeRequest { eye: ViewerEye::Right, reflect_output: false, ..reflected.clone() }).unwrap();
        for (x, y) in [(90, 117), (40, 8), (237, 240), (116, 16)] {
            let expected = rotated.locate(f64::from(SIDE - 1 - x), f64::from(SIDE - 1 - y));
            let actual = projector.locate(f64::from(x), f64::from(y));
            assert_equal_precision(expected.x_pixel_index, actual.x_pixel_index, 9);
            assert_equal_precision(expected.y_pixel_index, actual.y_pixel_index, 9);
            assert_equal_precision(expected.opacity, actual.opacity, 12);
        }
    }
}

#[test]
fn r5c_horizon_uses_the_recorded_orientation_threshold() {
    for (roll, reflect) in [(2.4, None), (99.9, Some(false)), (100.0, Some(true))] {
        let clip = r5c_clip();
        let factory = FactoryLensModel {
            source: CalibrationSource::ClipMetadata,
            camera_roll_degrees: Some(roll),
            camera_tilt_degrees: Some(0.0),
            ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), clip.width, clip.height, None, None)
                .unwrap()
        };
        let settings = calibrated_settings(&clip, &factory, ProjectionMode::Precise);
        let automatic = settings.with_auto_horizon_for(&clip, true, true);
        assert_eq!(reflect, automatic.recorded_equirectangular_orientation.map(|orientation| orientation.reflect_output));
        if reflect.is_none() {
            assert_eq!(settings.with_auto_horizon(true, true), automatic);
        }

        let without_profile = MediaInfo { raw_camera_profile: None, ..clip.clone() };
        assert_eq!(
            settings,
            ConversionSettings { horizon: settings.horizon, ..settings.with_auto_horizon_for(&without_profile, true, true) }
        );
    }
}

fn r5c_clip() -> MediaInfo {
    let mut note = [0_u8; 66];
    let directory: [u8; 34] = [
        73, 73, 42, 0, 8, 0, 0, 0, 2, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0x18, 0x02, 0, 0x40, 0x34, 0x40, 3, 0, 14, 0, 0, 0, 38, 0,
        0, 0,
    ];
    note[..directory.len()].copy_from_slice(&directory);
    MediaInfo {
        path: "fixture.CRM".to_string(),
        width: 8192,
        height: 4320,
        bit_depth: 12,
        video_codec: "crx".to_string(),
        pixel_format: "bayer_rggb16le".to_string(),
        raw_camera_profile: Some(RawCameraProfile::from_maker_note(&note).expect("an R5 C profile")),
        ..clip()
    }
}
// ---- PreciseRemapRequests ---------------------------------------------------

#[test]
fn requests_are_left_eye_then_right_eye_with_the_edited_model_and_the_horizon() {
    let settings = ConversionSettings { horizon: Rotation::new(1.0, 2.0, 3.0), ..precise_settings() };

    // The circle in the LEFT half of the frame is the viewer's RIGHT eye on this lens.
    let settings = ConversionSettings {
        left_eye: EyeCalibration {
            center_x_pixels: 950.0,
            center_y_pixels: 1100.0,
            yaw_degrees: -0.8,
            ..settings.left_eye
        },
        ..settings
    };

    let requests = create(&settings, 2048, FRAME_WIDTH, FRAME_HEIGHT);

    assert_eq!(vec![ViewerEye::Left, ViewerEye::Right], requests.iter().map(|request| request.eye).collect::<Vec<_>>());
    for request in &requests {
        assert_eq!(2048, request.output_eye_size_pixels);
        assert_eq!(Rotation::new(1.0, 2.0, 3.0), request.horizon);
        assert!(request.eye_rotation.is_none()); // the angles travel inside the model
        assert_eq!(0.0, request.center_shift_x_pixels);
        assert_eq!(0.0, request.center_shift_y_pixels);
    }

    let right_eye = requests[1].lens_model.right_eye;
    assert_eq!(950.0, right_eye.center_x_pixels);
    assert_eq!(1100.0, right_eye.center_y_pixels);
    assert_eq!(-0.8, requests[1].effective_eye_rotation().yaw_degrees);
    assert!(requests[0].lens_model.left_eye.center_x_pixels > f64::from(FRAME_WIDTH) / 2.0);
}

#[test]
fn mask_setting_becomes_the_engines_mask() {
    for (setting, expected_engine_mode) in [
        (LensMaskMode::Automatic, RemapMaskMode::HardEdge),
        (LensMaskMode::Off, RemapMaskMode::None),
        (LensMaskMode::HardEdge, RemapMaskMode::HardEdge),
        (LensMaskMode::Feathered, RemapMaskMode::Feathered),
    ] {
        let settings = ConversionSettings { lens_mask: setting, ..precise_settings() };

        let requests = create(&settings, 512, FRAME_WIDTH, FRAME_HEIGHT);

        assert!(requests.iter().all(|request| request.mask_mode == expected_engine_mode));
        assert!(requests.iter().all(|request| !request.hide_neighbour_lens)); // a 140 degree lens cannot see its neighbour
    }
}

#[test]
fn lens_wider_than_a_half_sphere_gets_the_neighbour_lens_fade_for_automatic_and_feathered() {
    for (setting, expected) in [
        (LensMaskMode::Automatic, true),
        (LensMaskMode::Feathered, true),
        (LensMaskMode::Off, false),
        (LensMaskMode::HardEdge, false),
    ] {
        let requests = create(&wide_settings(setting), 512, 8192, 4320);

        assert!(requests.iter().all(|request| request.hide_neighbour_lens == expected));
    }
}

#[test]
fn stabilized_mask_uses_its_own_rotation_and_keeps_both_fades_on() {
    for setting in [LensMaskMode::Off, LensMaskMode::HardEdge] {
        let settings = wide_settings(setting);
        let picture = Rotation::new(1.0, 2.0, 3.0);
        let mask = Rotation::new(0.1, 0.2, 0.3);

        let requests = precise_remap_requests::create(&settings, 512, 8192, 4320, Some(picture), Some(mask), true).unwrap();

        for request in &requests {
            assert_eq!(picture, request.stabilization);
            assert_eq!(mask, request.mask_stabilization);
            assert_eq!(RemapMaskMode::Feathered, request.mask_mode);
            assert!(request.hide_neighbour_lens);
        }
    }
}

#[test]
fn requests_for_a_reduced_frame_use_the_model_scaled_to_it() {
    let requests = create(&precise_settings(), 512, 960, 540);

    let model = &requests[0].lens_model;
    assert_eq!(960, model.frame_width_pixels);
    assert_eq!(540, model.frame_height_pixels);
    assert_equal_precision(
        precise_settings().lens_model.unwrap().left_eye.radius_90_pixels / 4.0,
        model.left_eye.radius_90_pixels,
        9,
    );
}

#[test]
fn requests_need_a_lens_model() {
    let manual = ConversionSettings::create_default(&clip(), &crate::lenses::lens_presets::all()[0]);

    assert!(matches!(
        precise_remap_requests::create(&manual, 512, FRAME_WIDTH, FRAME_HEIGHT, None, None, true),
        Err(Error::InvalidOperation { .. })
    ));
}

#[test]
fn half_height_rgb24_map_uses_even_rows_of_both_full_height_eyes() {
    const EYE_SIZE: usize = 64;
    const ROW_WIDTH: usize = 2 * EYE_SIZE;
    let settings = ConversionSettings { lens_mask: LensMaskMode::Feathered, ..precise_settings() };
    let requests = create(&settings, EYE_SIZE as i32, FRAME_WIDTH, FRAME_HEIGHT);
    let full = rgb24_preview_map::build(&requests, None, &none(), false, None, 0, None).unwrap();
    let half = rgb24_preview_map::build(&requests, None, &none(), true, None, 0, None).unwrap();

    assert_eq!(full.len() / 2, half.len());
    for row in 0..EYE_SIZE / 2 {
        assert!(
            half[row * ROW_WIDTH..(row + 1) * ROW_WIDTH] == full[2 * row * ROW_WIDTH..(2 * row + 1) * ROW_WIDTH],
            "Output row {row} must use full-height row {}.",
            2 * row
        );
    }
}

#[test]
fn feather_width_is_derived_from_the_settings_contract() {
    assert_eq!(ConversionSettings::LENS_MASK_FEATHER_FOV_DEGREES / 2.0, remap_mask::FEATHER_WIDTH_DEGREES);
}

#[test]
fn rgb24_projection_reuses_map_storage_across_changing_picture_and_mask_rotations() {
    const EYE_SIZE: i32 = 64;
    let settings = ConversionSettings { lens_mask: LensMaskMode::Feathered, ..precise_settings() };
    let first = precise_remap_requests::create(
        &settings,
        EYE_SIZE,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        Some(Rotation::new(1.0, 2.0, 3.0)),
        Some(Rotation::new(0.2, 0.1, -0.3)),
        true,
    )
    .unwrap();
    let later = precise_remap_requests::create(
        &settings,
        EYE_SIZE,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        Some(Rotation::new(-1.0, 2.0, -3.0)),
        Some(Rotation::new(-0.4, 0.2, 0.1)),
        true,
    )
    .unwrap();
    let storage = rgb24_preview_map::build(&first, None, &none(), false, None, 0, None).unwrap();
    let original = storage.clone();
    let storage_address = storage.as_ptr();
    let expected = rgb24_preview_map::build(&later, None, &none(), false, None, 0, None).unwrap();
    let actual = rgb24_preview_map::build(&later, None, &none(), false, Some(storage), 0, None).unwrap();

    // `Assert.Same(storage, actual)`: the storage handed in is the one that comes back.
    assert_eq!(storage_address, actual.as_ptr());
    assert!(original != actual);
    assert!(expected == actual);
}

// ---- RemapPlanCache -----------------------------------------------------------

fn small_request(horizon_yaw_degrees: f64, eye_size: i32) -> RemapEyeRequest {
    let settings = ConversionSettings { horizon: Rotation::new(horizon_yaw_degrees, 0.0, 0.0), ..precise_settings() };
    create(&settings, eye_size, FRAME_WIDTH, FRAME_HEIGHT).remove(0)
}

#[test]
fn cache_returns_the_same_map_for_an_equal_request_and_a_new_one_for_another_geometry() {
    let cache = RemapPlanCache::new(4, i64::MAX).unwrap();

    let first = cache.get_or_build(&small_request(0.0, 64), &none()).unwrap();
    let same_again = cache.get_or_build(&small_request(0.0, 64), &none()).unwrap(); // a separately built, equal request
    let other = cache.get_or_build(&small_request(1.0, 64), &none()).unwrap();

    assert!(Arc::ptr_eq(&first, &same_again));
    assert!(!Arc::ptr_eq(&first, &other));
    assert_eq!(2, cache.count());
}

#[test]
fn cache_drops_the_least_recently_used_map_when_it_holds_too_many() {
    let cache = RemapPlanCache::new(2, i64::MAX).unwrap();
    let a = cache.get_or_build(&small_request(0.0, 64), &none()).unwrap();
    cache.get_or_build(&small_request(1.0, 64), &none()).unwrap();

    assert!(Arc::ptr_eq(&a, &cache.get_or_build(&small_request(0.0, 64), &none()).unwrap())); // "a" is now the most recently used
    cache.get_or_build(&small_request(2.0, 64), &none()).unwrap(); // drops the map for yaw 1

    assert_eq!(2, cache.count());
    assert!(Arc::ptr_eq(&a, &cache.get_or_build(&small_request(0.0, 64), &none()).unwrap()));
}

#[test]
fn cache_keeps_within_its_byte_limit_but_always_keeps_the_newest_map() {
    let cache = RemapPlanCache::new(100, 1).unwrap();

    cache.get_or_build(&small_request(0.0, 64), &none()).unwrap();
    cache.get_or_build(&small_request(1.0, 64), &none()).unwrap();

    assert_eq!(1, cache.count());
}

#[test]
fn cache_passes_cancellation_to_the_build() {
    let cache = RemapPlanCache::new(2, i64::MAX).unwrap();
    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();

    assert!(matches!(
        cache.get_or_build(&small_request(0.0, 256), &cancellation.token()),
        Err(Error::OperationCanceled)
    ));
    assert_eq!(0, cache.count());
}
