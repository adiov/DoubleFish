//! Version 1 links must preserve the engine's projection requests exactly.

use std::fs;
use std::path::Path;

use serde_json::{json, Value};

use super::{link_file_path, ClipLink, RecordingCheck};
use crate::api::{
    CalibrationSource, ColorTransform, ConversionSettings, DistortionCoefficients, EyeCalibration, FactoryEyeModel,
    FactoryLensModel, LensMaskMode, MediaInfo, ProjectionMode, Rational, Rotation, StabilizationPath, TheaterCrop,
    TrimRange, VideoOutputLayout,
};
use crate::calibration::camera_attitude::Orientation;
use crate::color::eye_match::EyeMatch;
use crate::remap::{precise_remap_requests, RemapEyeRequest};
use crate::support::{base64_encode, test_support::ScratchFolder};
use crate::TimeSpan;

pub(super) fn media(folder: &ScratchFolder) -> MediaInfo {
    let path = folder.path_text_of("pattern.mp4");
    fs::write(&path, b"test").unwrap();
    MediaInfo { path, width: 1024, height: 540, frame_rate: Rational::new(30000, 1001), ..Default::default() }
}

pub(super) fn settings() -> ConversionSettings {
    let lens = FactoryLensModel {
        lens_name: "Synthetic".into(),
        fov_degrees: 180.0,
        left_eye: FactoryEyeModel::new(768.0, 270.0, 245.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        right_eye: FactoryEyeModel::new(256.0, 270.0, 245.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: 36.0,
        sensor_height_millimetres: 19.0,
        baseline_millimetres: 60.0,
        frame_width_pixels: 1024,
        frame_height_pixels: 540,
        ..Default::default()
    };
    ConversionSettings {
        left_eye: EyeCalibration::new(256.0, 270.0, 245.0, 180.0),
        right_eye: EyeCalibration::new(768.0, 270.0, 245.0, 180.0),
        output_eye_size_pixels: 512,
        lens_model: Some(lens),
        ..Default::default()
    }
}

fn analysis(has_mask: bool) -> StabilizationPath {
    let turns = [
        Rotation::new(-0.0, 0.125, -0.5),
        Rotation::new(0.1, -0.2, 0.3),
        Rotation::new(1.0 / 3.0, 1.0 / 7.0, -1.0 / 9.0),
    ];
    let masks = [turns[2], turns[0], turns[1]];
    StabilizationPath::new(4, &turns, has_mask.then_some(&masks[..])).unwrap()
}

fn capture(media: &MediaInfo, settings: &ConversionSettings) -> ClipLink {
    ClipLink::capture(media, Some(10), settings, VideoOutputLayout::Stereo180, TheaterCrop::Wide, "test").unwrap()
}

fn requests(settings: &ConversionSettings, frame: i64, theater: bool) -> Vec<RemapEyeRequest> {
    let (correction, mask) = match &settings.stabilization {
        Some(path) => (Some(path.get_correction(frame).unwrap()), path.get_mask_correction(frame).unwrap()),
        None => (None, None),
    };
    precise_remap_requests::create(settings, 512, 1024, 540, correction, mask, !theater).unwrap()
}

#[test]
fn round_trip_preserves_geometry_and_every_projected_eye_request() {
    let folder = ScratchFolder::new("link-geometry");
    let media = media(&folder);
    for (single, swap, reflection, mask, path) in [
        (false, true, None, LensMaskMode::Automatic, None),
        (false, false, Some(false), LensMaskMode::Off, Some(analysis(false))),
        (false, true, Some(true), LensMaskMode::HardEdge, Some(analysis(true))),
        (true, false, None, LensMaskMode::Feathered, None),
    ] {
        let mut original = settings();
        original.swap_eyes = swap;
        original.is_single_fisheye = single;
        original.lens_mask = mask;
        original.horizon = Rotation::new(-3.2, 2.4, -0.125);
        original.recorded_equirectangular_orientation = reflection.map(|reflect_output| Orientation {
            levelling: Rotation::new(0.12345678901234568, -1.25, 176.0), reflect_output,
        });
        original.stabilization = path;
        original.left_eye.center_x_pixels += 1.1;
        original.left_eye.yaw_degrees = -0.234;
        original.left_eye.pitch_degrees = 0.072;
        original.right_eye.center_y_pixels -= 2.3;
        original.right_eye.roll_degrees = 0.031;
        let lens = original.lens_model.as_mut().unwrap();
        lens.is_single_fisheye = single;
        lens.distortion_percent_coefficients = DistortionCoefficients::new(&[0.1, 0.02, 0.003, -0.4, 0.005, -0.06]).unwrap();
        lens.source = CalibrationSource::LensDefault;
        lens.left_design_centre_nanometres = Some((10, 12));
        lens.right_design_centre_nanometres = Some((-43, 42));
        lens.left_calibration_shift_nanometres = (-23, 45);
        lens.right_calibration_shift_nanometres = (14, -52);
        lens.left_eye.magnify_horizontal = 1.00013;
        lens.right_eye.magnify_vertical = 0.99999;
        lens.left_eye.yaw_degrees = 0.072;
        lens.right_eye.pitch_degrees = -0.18;
        lens.right_eye.roll_degrees = 0.123;
        lens.camera_roll_degrees = Some(-0.3);
        lens.camera_tilt_degrees = Some(0.4);
        lens.is_eos_r5c = true;
        lens.has_reference_parallax_correction = true;
        if single {
            original.left_eye.center_x_pixels = 512.0;
            original.right_eye = original.left_eye;
            lens.left_eye_is_right_half_of_frame = false;
            lens.left_eye.center_x_pixels = 512.0;
            lens.right_eye = lens.left_eye;
        }

        for layout in [VideoOutputLayout::Stereo180, VideoOutputLayout::StereoTheater] {
            let link = ClipLink::capture(&media, Some(10), &original, layout, TheaterCrop::Tall, "test").unwrap();
            let restored = ClipLink::from_json(&link.to_json()).unwrap();
            assert_eq!(restored.output().layout, layout);
            assert_eq!(restored.output().theater_crop, TheaterCrop::Tall);
            assert_eq!(restored.output().eye_size, original.output_eye_size_pixels);
            assert_eq!(*restored.settings(), ConversionSettings { projection: ProjectionMode::Precise, ..original.clone() });
            for frame in 4..=6 {
                assert_eq!(
                    requests(restored.settings(), frame, layout.is_theater()),
                    requests(&original, frame, layout.is_theater()),
                    "{frame}, {layout:?}, {mask:?}"
                );
            }
        }
    }
}

#[test]
fn capture_requires_a_model_and_excludes_development_colour_matching_and_trim() {
    let folder = ScratchFolder::new("link-settings");
    let media = media(&folder);
    let mut original = settings();
    original.color = ColorTransform::from_cube_lut("example.cube").unwrap();
    original.eye_match = EyeMatch::new([1.1, 0.92, 1.0]);
    original.raw_development = Some(Default::default());
    original.trim = TrimRange::new(Some(TimeSpan::from_seconds(0.1)), None);
    let link = ClipLink::capture(&media, None, &original, VideoOutputLayout::Mono360, TheaterCrop::Square, "test").unwrap();
    assert_eq!(*link.settings(), ConversionSettings { projection: ProjectionMode::Precise, ..settings() });
    let restored = ClipLink::from_json(&link.to_json()).unwrap();
    assert_eq!(restored.settings(), link.settings());
    assert_eq!(restored.source().frame_count, None);
    original.lens_model = None;
    assert!(ClipLink::capture(&media, None, &original, VideoOutputLayout::Mono180, TheaterCrop::Wide, "test").is_err());
}

fn bits(rotation: Rotation) -> [u64; 3] {
    [rotation.yaw_degrees, rotation.pitch_degrees, rotation.roll_degrees].map(f64::to_bits)
}

#[test]
fn rotations_are_bit_exact_even_for_negative_zero_and_a_nonzero_first_frame() {
    let folder = ScratchFolder::new("link-rotations");
    let media = media(&folder);
    for has_mask in [false, true] {
        let path = analysis(has_mask);
        let settings = ConversionSettings { stabilization: Some(path.clone()), ..settings() };
        let text = capture(&media, &settings).to_json();
        let link = ClipLink::from_json(&text).unwrap();
        let saved = link.settings().stabilization.as_ref().unwrap();
        assert_eq!(saved.first_source_frame(), 4);
        assert_eq!(saved.frame_count(), 3);
        let mut bytes = vec![];
        for frame in 4..=6 {
            let turn = path.get_correction(frame).unwrap();
            let mask = path.get_mask_correction(frame).unwrap();
            assert_eq!(bits(saved.get_correction(frame).unwrap()), bits(turn));
            assert_eq!(saved.get_mask_correction(frame).unwrap().map(bits), mask.map(bits));
            for rotation in std::iter::once(turn).chain(mask) {
                bytes.extend(bits(rotation).into_iter().flat_map(u64::to_le_bytes));
            }
        }
        let json: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["Stabilization"], json!({
            "FirstFrame": 4, "FrameCount": 3, "HasMask": has_mask, "Rotations": base64_encode(&bytes),
        }));
    }
}

// Keep the fixture in the test source so the source archive includes it.
const VERSION_ONE: &str = r#"
{
    "Format":"DoubleFish link",
    "Geometry":{
        "Horizon":{"PitchDegrees":0.0,"RollDegrees":0.0,"YawDegrees":0.0},
        "IsSingleFisheye":false,
        "LeftEye":{
            "CenterXPixels":256.0,"CenterYPixels":270.0,"FovDegrees":180.0,
            "PitchDegrees":0.0,"RadiusPixels":245.0,"RollDegrees":0.0,"YawDegrees":0.0
        },
        "LensMask":"Automatic",
        "LensModel":{
            "BaselineMillimetres":60.0,"CameraRollDegrees":null,"CameraTiltDegrees":null,
            "DistortionPercentCoefficients":[0.0,0.0,0.0,0.0,0.0,0.0],
            "FovDegrees":180.0,"FrameHeightPixels":540,"FrameWidthPixels":1024,
            "HasReferenceParallaxCorrection":false,"IsEosR5c":false,"IsSingleFisheye":false,
            "LeftCalibrationShiftNanometres":[0,0],"LeftDesignCentreNanometres":null,
            "LeftEye":{
                "CenterXPixels":768.0,"CenterYPixels":270.0,"MagnifyHorizontal":1.0,"MagnifyVertical":1.0,
                "PitchDegrees":0.0,"Radius90Pixels":245.0,"RollDegrees":0.0,"YawDegrees":0.0
            },
            "LeftEyeIsRightHalfOfFrame":true,"LensName":"Synthetic",
            "RightCalibrationShiftNanometres":[0,0],"RightDesignCentreNanometres":null,
            "RightEye":{
                "CenterXPixels":256.0,"CenterYPixels":270.0,"MagnifyHorizontal":1.0,"MagnifyVertical":1.0,
                "PitchDegrees":0.0,"Radius90Pixels":245.0,"RollDegrees":0.0,"YawDegrees":0.0
            },
            "SensorHeightMillimetres":19.0,"SensorWidthMillimetres":36.0,"Source":"ClipMetadata"
        },
        "RecordedOrientation":null,
        "RightEye":{
            "CenterXPixels":768.0,"CenterYPixels":270.0,"FovDegrees":180.0,
            "PitchDegrees":0.0,"RadiusPixels":245.0,"RollDegrees":0.0,"YawDegrees":0.0
        },
        "SwapEyes":true
    },
    "Output":{"EyeSize":512,"Layout":"Stereo180","TheaterCrop":"Wide"},
    "Source":{
        "FileName":"pattern.mp4","FrameCount":10,"FrameRateDenominator":1001,
        "FrameRateNumerator":30000,"Height":540,"Length":4,"Width":1024
    },
    "Stabilization":null,"Version":1,"WrittenBy":"test","WrittenUtc":"2026-01-02T03:04:05Z"
}
"#;

#[test]
fn golden_version_one() {
    let folder = ScratchFolder::new("link-format");
    let link = capture(&media(&folder), &settings());
    let saved = ClipLink::from_json(VERSION_ONE).unwrap();
    assert_eq!(saved.settings(), link.settings());
    let expected = VERSION_ONE.lines().map(str::trim).collect::<String>();
    assert_eq!(link.to_json().replace(link.written_utc(), saved.written_utc()), expected);
}

#[test]
fn rejects_unknown_formats_and_versions_and_invalid_source_or_lens_fields() {
    let document: Value = serde_json::from_str(VERSION_ONE).unwrap();
    for (field, invalid) in [
        ("/Format", json!("Other")),
        ("/Version", json!(0)),
        ("/Version", json!(2)),
        ("/Source/FrameCount", json!(2_000_001)),
        ("/Geometry/LensModel/FrameWidthPixels", json!(1023)),
        ("/Geometry/LensModel/FrameHeightPixels", json!(539)),
        ("/Geometry/LensModel/DistortionPercentCoefficients", json!([0, 0, 0, 0, 0])),
        ("/Geometry/LensModel", Value::Null),
        ("/Geometry/LensMask", json!("Unknown")),
    ] {
        let mut bad = document.clone();
        *bad.pointer_mut(field).unwrap() = invalid;
        let message = ClipLink::from_json(&bad.to_string()).err().unwrap_or_else(|| panic!("accepted {field}"));
        if field == "/Version" {
            assert!(message.contains("newer DoubleFish"), "{message}");
        }
    }
    for axis in ["Width", "Height"] {
        for size in [1, 32768] {
            let mut bad = document.clone();
            bad["Source"][axis] = json!(size);
            bad["Geometry"]["LensModel"][format!("Frame{axis}Pixels")] = json!(size);
            assert!(ClipLink::from_json(&bad.to_string()).is_err(), "{axis} of {size}");
        }
    }
    assert!(ClipLink::from_json(&VERSION_ONE.replace("768.0", "1e999")).is_err());
}

#[test]
fn horizon_and_recorded_levelling_obey_the_portable_rotation_limits() {
    let mut document: Value = serde_json::from_str(VERSION_ONE).unwrap();
    let limit = json!({"YawDegrees": -180.000001, "PitchDegrees": 90.000001, "RollDegrees": 180.000001});
    document["Geometry"]["Horizon"] = limit.clone();
    document["Geometry"]["RecordedOrientation"] = json!({"Levelling": limit, "ReflectOutput": true});
    ClipLink::from_json(&document.to_string()).unwrap();

    for path in ["/Geometry/Horizon", "/Geometry/RecordedOrientation/Levelling"] {
        for (axis, angle) in [("YawDegrees", 180.000002), ("PitchDegrees", -90.000002), ("RollDegrees", -180.000002)] {
            let mut bad = document.clone();
            bad.pointer_mut(path).unwrap()[axis] = json!(angle);
            assert!(ClipLink::from_json(&bad.to_string()).is_err(), "{path}/{axis}");
        }
    }
}

#[test]
fn rejects_malformed_payloads_counts_ranges_and_invalid_picture_or_mask_rotations() {
    let mut document: Value = serde_json::from_str(VERSION_ONE).unwrap();
    for has_mask in [false, true] {
        let size = if has_mask { 48 } else { 24 };
        let valid = json!({
            "FirstFrame": 0, "FrameCount": 1, "HasMask": has_mask, "Rotations": base64_encode(&vec![0; size])
        });
        document["Stabilization"] = valid.clone();
        ClipLink::from_json(&document.to_string()).unwrap();

        for (field, value) in [
            ("FirstFrame", json!(-1)),
            ("FirstFrame", json!(10)),
            ("FrameCount", json!(0)),
            ("FrameCount", json!(2_000_001)),
            ("Rotations", json!("%%%=")),
            ("Rotations", json!(base64_encode(&vec![0; size - 1]))),
            ("Rotations", json!(base64_encode(&vec![0; size + 1]))),
        ] {
            document["Stabilization"] = valid.clone();
            document["Stabilization"][field] = value;
            assert!(ClipLink::from_json(&document.to_string()).is_err(), "{field}, mask={has_mask}");
        }

        document["Stabilization"] = valid;
        for (axis, invalid) in [(0, f64::NAN), (1, f64::INFINITY), (0, 180.000002), (1, -90.000002), (2, -180.000002)] {
            // Corrupt the mask in a two-rotation record and the picture otherwise.
            let offset = size - 24 + axis * 8;
            let mut payload = vec![0; size];
            payload[offset..offset + 8].copy_from_slice(&invalid.to_le_bytes());
            document["Stabilization"]["Rotations"] = json!(base64_encode(&payload));
            assert!(ClipLink::from_json(&document.to_string()).is_err(), "{invalid}, mask={has_mask}");
        }
    }
}

#[test]
fn unknown_properties_at_each_level_are_ignored() {
    let link = ClipLink::from_json(VERSION_ONE).unwrap();
    let mut extended: Value = serde_json::from_str(VERSION_ONE).unwrap();
    for path in ["", "/Source", "/Output", "/Geometry", "/Geometry/LensModel", "/Geometry/LensModel/LeftEye"] {
        extended.pointer_mut(path).unwrap()["Extension"] = json!({"Future":true});
    }
    assert_eq!(ClipLink::from_json(&extended.to_string()).unwrap().to_json(), link.to_json());
}

#[test]
fn read_enforces_the_size_limit_and_checks_the_recordings_byte_length_only() {
    let folder = ScratchFolder::new("link-file");
    let media = media(&folder);
    let path = Path::new(&media.path);
    let destination = link_file_path(path);
    fs::write(&destination, capture(&media, &settings()).to_json()).unwrap();
    let link = ClipLink::read(&destination).unwrap();
    assert_eq!(link.source().file_name, "pattern.mp4");
    assert_eq!(link.source().frame_rate, media.frame_rate);
    assert_eq!(link.source().length, 4);
    assert_eq!(link.check_recording(path), RecordingCheck::Matches);
    let other = folder.path_of("another.mp4");
    assert_eq!(link.check_recording(&other), RecordingCheck::Unreadable);
    fs::write(&other, b"else").unwrap();
    assert_eq!(link.check_recording(&other), RecordingCheck::Matches);
    fs::write(&other, b"changed").unwrap();
    assert_eq!(link.check_recording(&other), RecordingCheck::LengthDiffers);
    fs::File::create(&destination).unwrap().set_len(64 * 1024 * 1024 + 1).unwrap();
    let message = ClipLink::read(&destination).err().expect("oversized link accepted");
    assert!(message.contains("64"), "{message}");
}

#[test]
fn link_file_path_appends_the_suffix_to_the_whole_name() {
    let path = Path::new("Small clips").join("雪 1.mp4");
    assert_eq!(link_file_path(&path), Path::new("Small clips").join("雪 1.mp4.doublefish-link.json"));
}
