//! Port of tests/DoubleFish.Core.Tests/Calibration/OpticalCentreFollowsParallaxTests.cs.
//!
//! The RAW lens packet uses design centres without parallax and the corrected centres when a
//! saved parallax result is enabled.

use doublefish_crx::CrxRect;

use crate::api::{CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel, RawDevelopmentSettings};
use crate::calibration::clip_calibration;
use crate::calibration::raw_lens_profile::RawLensProfile;
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
use crate::ffmpeg::cinema_raw_full_development_session::{CinemaRawFullDevelopmentSession, TryOpenOptions};
use crate::ffmpeg::media_probe;
use crate::CancellationToken;

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// xUnit's `Assert.Equal(expected, actual, tolerance)` for floats.
#[track_caller]
fn assert_near(expected: f32, actual: f32, tolerance: f32) {
    assert!((expected - actual).abs() <= tolerance, "expected {expected}, actual {actual}");
}

fn picture() -> CrxRect {
    CrxRect::new(16, 8, 8192, 4320)
}

#[test]
fn try_create_r5c_moves_only_the_corrected_half_by_the_centre_offset() {
    let profile = RawLensProfile::try_read(&create_profile()).unwrap();
    let factory = create_model();
    // The right eye is recorded in the left half of the frame. Pan and tilt change with the centre.
    let corrected = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + 18.0,
            center_y_pixels: factory.right_eye.center_y_pixels - 45.0,
            yaw_degrees: -1.5,
            pitch_degrees: -0.1875,
            ..factory.right_eye
        },
        ..factory.clone()
    };

    let before = RawOpticalCorrections::try_create(Some(&profile), Some(&factory), 8224, 4336, picture(), false, true, false).unwrap();
    let after =
        RawOpticalCorrections::try_create(Some(&profile), Some(&corrected), 8224, 4336, picture(), false, true, false).unwrap();

    assert_near(2016.25, before.first_half_centre.0, 0.001);
    assert_near(2118.5, before.first_half_centre.1, 0.001);
    assert_near(before.first_half_centre.0 + 18.0, after.first_half_centre.0, 0.001);
    assert_near(before.first_half_centre.1 - 45.0, after.first_half_centre.1, 0.001);
    assert_eq!(before.second_half_centre, after.second_half_centre);

    // Pan and tilt alone leave both centres where they were.
    let turned = FactoryLensModel {
        right_eye: FactoryEyeModel { yaw_degrees: -1.5, pitch_degrees: -0.1875, ..factory.right_eye },
        ..factory.clone()
    };
    assert_eq!(
        Some(before),
        RawOpticalCorrections::try_create(Some(&profile), Some(&turned), 8224, 4336, picture(), false, true, false)
    );
}

#[test]
fn try_create_r5c_design_optics_leave_the_per_unit_model_unchanged() {
    let profile = RawLensProfile::try_read(&create_profile()).unwrap();
    let factory = FactoryLensModel {
        left_design_centre_nanometres: Some((9_250_000, 0)),
        right_design_centre_nanometres: Some((-9_250_000, 0)),
        ..create_model()
    };

    let optics =
        RawOpticalCorrections::try_create(Some(&profile), Some(&factory), 8224, 4336, picture(), false, true, true).unwrap();

    assert_near(2009.7273, optics.first_half_centre.0, 0.001);
    assert_near(6214.2727, optics.second_half_centre.0, 0.001);
    assert_eq!(2168.0, optics.first_half_centre.1);
    assert_eq!(2168.0, optics.second_half_centre.1);
    assert_eq!(2000.25, factory.right_eye.center_x_pixels);
    assert_eq!(6200.75, factory.left_eye.center_x_pixels);
}

/// Runs with a local EOS R5 C RF5.2mm clip in `DOUBLEFISH_TEST_R5C_CLIP`.
#[test]
fn session_centres_optics_on_the_lens_model_it_is_given() {
    let Some(clip) = crate::support::test_support::file_text(CLIP_VARIABLE) else {
        println!("session_centres_optics_on_the_lens_model_it_is_given skipped: {CLIP_VARIABLE} names no clip.");
        return;
    };

    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let factory = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();
    // Zero the corrections for one eye, then move the other by a known offset.
    let pitch = factory.sensor_width_millimetres * 1_000_000.0 / f64::from(factory.frame_width_pixels);
    let at_design_centre = |eye: &FactoryEyeModel, centre: (i32, i32)| FactoryEyeModel {
        center_x_pixels: f64::from(factory.frame_width_pixels) / 2.0 + f64::from(centre.0) / pitch,
        center_y_pixels: f64::from(factory.frame_height_pixels) / 2.0 - f64::from(centre.1) / pitch,
        ..*eye
    };
    let left_design = at_design_centre(&factory.left_eye, factory.left_design_centre_nanometres.unwrap());
    let right_design = at_design_centre(&factory.right_eye, factory.right_design_centre_nanometres.unwrap());
    let design = FactoryLensModel { left_eye: left_design, right_eye: right_design, ..factory.clone() };
    let in_left_half = *design.get_eye(design.eye_in_left_half_of_frame());
    let moved = FactoryEyeModel {
        center_x_pixels: in_left_half.center_x_pixels + 18.0,
        center_y_pixels: in_left_half.center_y_pixels - 45.0,
        ..in_left_half
    };
    let corrected = FactoryLensModel {
        has_reference_parallax_correction: true,
        ..if design.left_eye_is_right_half_of_frame {
            FactoryLensModel { right_eye: moved, ..design.clone() }
        } else {
            FactoryLensModel { left_eye: moved, ..design.clone() }
        }
    };
    let settings = RawDevelopmentSettings { correct_peripheral_illumination: true, ..RawDevelopmentSettings::default() };

    let develop = |lens: Option<&FactoryLensModel>| -> Vec<u16> {
        let mut session = CinemaRawFullDevelopmentSession::try_open(
            &source,
            &settings,
            &none,
            TryOpenOptions { lens, export_optics: true, ..TryOpenOptions::default() },
        )
        .unwrap()
        .expect("a session");
        let developed = session.try_develop(0, &none, false, false, None, None).unwrap();
        developed.expect("a developed frame").to_vec()
    };

    let without_model = develop(None);
    let with_factory = develop(Some(&factory));
    let with_scaled = develop(Some(&corrected.scale_to(source.width / 2, source.height / 2).unwrap()));
    let with_corrected = develop(Some(&corrected));

    // No model, the factory model and a model that is not at the clip's own size all mean the design centres.
    assert!(without_model == with_factory);
    assert!(without_model == with_scaled);

    // The corrected model changes the left half and leaves the right half exactly alone.
    assert_only_left_half_changed(&with_factory, &with_corrected, source.width, source.height);
}

fn assert_only_left_half_changed(expected_frame: &[u16], actual_frame: &[u16], width: i32, height: i32) {
    let stride = width as usize * 3;
    let margin = 64 * 3;
    let mut left_changed = false;
    for y in 0..height as usize {
        let expected = &expected_frame[y * stride..(y + 1) * stride];
        let actual = &actual_frame[y * stride..(y + 1) * stride];
        left_changed |= expected[..stride / 2 - margin] != actual[..stride / 2 - margin];
        assert!(expected[stride / 2 + margin..] == actual[stride / 2 + margin..], "right half changed in row {y}");
    }

    assert!(left_changed);
}

fn create_model() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_owned(),
        fov_degrees: 190.0,
        distortion_percent_coefficients: DistortionCoefficients::NONE,
        left_eye: FactoryEyeModel::new(6200.75, 2180.5, 1842.0, 1.0, 1.0, 0.25, 0.125, -0.0625),
        right_eye: FactoryEyeModel::new(2000.25, 2110.5, 1842.0, 1.0, 1.0, 0.25, 0.125, 0.03125),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: 36.0448,
        sensor_height_millimetres: 19.008,
        baseline_millimetres: 60.0,
        source: CalibrationSource::ClipMetadata,
        frame_width_pixels: 8192,
        frame_height_pixels: 4320,
        ..FactoryLensModel::default()
    }
}

// The same synthetic lens packet as RawChromaticAberrationTests: pitch 4.4 um, aberration only.
fn create_profile() -> Vec<u8> {
    let radii: [u16; 5] = [17, 31, 39, 54, 78];
    let red: [u16; 5] = [0x4185, 0x4500, 0x4ae3, 0x1000, 0x3e15];
    let blue: [u16; 5] = [0x3c0a, 0x1000, 0x33d2, 0x4300, 0x5000];
    let mut packet = vec![0_u8; 0x3da];
    let mut set_word = |offset: usize, value: u16| packet[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    set_word(0, 0x3061);
    set_word(0x20, 4400);
    set_word(0x82, radii.len() as u16);
    set_word(0x3d8, 0x40);
    for i in 0..radii.len() {
        let offset = i * 2;
        set_word(0x252 + offset, red[i]);
        set_word(0x280 + offset, blue[i]);
        set_word(0x2ae + offset, radii[i]);
    }

    packet
}
