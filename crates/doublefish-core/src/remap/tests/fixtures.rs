//! The lens models the ported tests use, with the exact values the C# gives
//! (`FactoryLensDefaults.CreateModel`).
//!
//! The C# tests call `FactoryLensDefaults.CreateModel`; `remap_test_support::fixtures_are_what_create_model_gives`
//! checks that the Rust port of it gives these same values.

use crate::api::{CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel};

/// `FactoryLensDefaults.CreateModel(FactoryLensDefaults.RfS39mmDualFisheye, 3840, 2160)`.
pub(crate) fn design_39mm_3840x2160() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF-S3.9mm F3.5 STM DUAL FISHEYE".to_string(),
        is_single_fisheye: false,
        fov_degrees: f64::from_bits(0x4061800000000000),
        distortion_percent_coefficients: DistortionCoefficients::new(&[
            f64::from_bits(0x3F6850A86B086E9E),
            f64::from_bits(0xC01A31C3791C8ADD),
            f64::from_bits(0x3FD8654C68FA42FA),
            f64::from_bits(0x4002414A627C92B4),
            f64::from_bits(0x3FF95D14FFB2D115),
            f64::from_bits(0xBFE2C3F0619FDE50),
        ])
        .expect("six coefficients"),
        left_eye: FactoryEyeModel::new(f64::from_bits(0x40A6EE1B86E1B86E), f64::from_bits(0x4090E00000000000), f64::from_bits(0x40904C4667E8F8C8), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        right_eye: FactoryEyeModel::new(f64::from_bits(0x408C4791E4791E48), f64::from_bits(0x4090E00000000000), f64::from_bits(0x40904C4667E8F8C8), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: f64::from_bits(0x403651EB851EB852),
        sensor_height_millimetres: f64::from_bits(0x40291C28F5C28F5C),
        left_design_centre_nanometres: Some((5900000, 0)),
        right_design_centre_nanometres: Some((-5900000, 0)),
        has_reference_parallax_correction: false,
        is_eos_r5c: false,
        left_calibration_shift_nanometres: (0, 0),
        right_calibration_shift_nanometres: (0, 0),
        baseline_millimetres: f64::from_bits(0x404E000000000000),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 3840,
        frame_height_pixels: 2160,
    }
}

/// `FactoryLensDefaults.CreateModel(FactoryLensDefaults.Rf52mmDualFisheye, 8192, 4320)`.
pub(crate) fn design_52mm_8192x4320() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_string(),
        is_single_fisheye: false,
        fov_degrees: f64::from_bits(0x4067C00000000000),
        distortion_percent_coefficients: DistortionCoefficients::new(&[
            f64::from_bits(0x3FD85657FB69984A),
            f64::from_bits(0xC01B706F69446738),
            f64::from_bits(0x4036D2DBF8B9BAA1),
            f64::from_bits(0xC04737549F94855E),
            f64::from_bits(0x4048C5C51DABE271),
            f64::from_bits(0xC0336064DC22AB26),
        ])
        .expect("six coefficients"),
        left_eye: FactoryEyeModel::new(f64::from_bits(0x40B838E38E38E38E), f64::from_bits(0x40A0E00000000000), f64::from_bits(0x409CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        right_eye: FactoryEyeModel::new(f64::from_bits(0x409F1C71C71C71C7), f64::from_bits(0x40A0E00000000000), f64::from_bits(0x409CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: f64::from_bits(0x4042000000000000),
        sensor_height_millimetres: f64::from_bits(0x4032FC0000000000),
        left_design_centre_nanometres: Some((9250000, 0)),
        right_design_centre_nanometres: Some((-9250000, 0)),
        has_reference_parallax_correction: false,
        is_eos_r5c: false,
        left_calibration_shift_nanometres: (0, 0),
        right_calibration_shift_nanometres: (0, 0),
        baseline_millimetres: f64::from_bits(0x404E000000000000),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 8192,
        frame_height_pixels: 4320,
    }
}

/// `FactoryLensDefaults.CreateModel(FactoryLensDefaults.Rf52mmDualFisheye, 256, 135)`.
pub(crate) fn design_52mm_256x135() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_string(),
        is_single_fisheye: false,
        fov_degrees: f64::from_bits(0x4067C00000000000),
        distortion_percent_coefficients: DistortionCoefficients::new(&[
            f64::from_bits(0x3FD85657FB69984A),
            f64::from_bits(0xC01B706F69446738),
            f64::from_bits(0x4036D2DBF8B9BAA1),
            f64::from_bits(0xC04737549F94855E),
            f64::from_bits(0x4048C5C51DABE271),
            f64::from_bits(0xC0336064DC22AB26),
        ])
        .expect("six coefficients"),
        left_eye: FactoryEyeModel::new(f64::from_bits(0x406838E38E38E38E), f64::from_bits(0x4050E00000000000), f64::from_bits(0x404CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        right_eye: FactoryEyeModel::new(f64::from_bits(0x404F1C71C71C71C7), f64::from_bits(0x4050E00000000000), f64::from_bits(0x404CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: f64::from_bits(0x4042000000000000),
        sensor_height_millimetres: f64::from_bits(0x4032FC0000000000),
        left_design_centre_nanometres: Some((9250000, 0)),
        right_design_centre_nanometres: Some((-9250000, 0)),
        has_reference_parallax_correction: false,
        is_eos_r5c: false,
        left_calibration_shift_nanometres: (0, 0),
        right_calibration_shift_nanometres: (0, 0),
        baseline_millimetres: f64::from_bits(0x404E000000000000),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 256,
        frame_height_pixels: 135,
    }
}

/// `FactoryLensDefaults.CreateModel(FactoryLensDefaults.Rf52mmDualFisheye, 1024, 540)`.
pub(crate) fn design_52mm_1024x540() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_string(),
        is_single_fisheye: false,
        fov_degrees: f64::from_bits(0x4067C00000000000),
        distortion_percent_coefficients: DistortionCoefficients::new(&[
            f64::from_bits(0x3FD85657FB69984A),
            f64::from_bits(0xC01B706F69446738),
            f64::from_bits(0x4036D2DBF8B9BAA1),
            f64::from_bits(0xC04737549F94855E),
            f64::from_bits(0x4048C5C51DABE271),
            f64::from_bits(0xC0336064DC22AB26),
        ])
        .expect("six coefficients"),
        left_eye: FactoryEyeModel::new(f64::from_bits(0x408838E38E38E38E), f64::from_bits(0x4070E00000000000), f64::from_bits(0x406CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        right_eye: FactoryEyeModel::new(f64::from_bits(0x406F1C71C71C71C7), f64::from_bits(0x4070E00000000000), f64::from_bits(0x406CBBCD8A6D3BA6), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: f64::from_bits(0x4042000000000000),
        sensor_height_millimetres: f64::from_bits(0x4032FC0000000000),
        left_design_centre_nanometres: Some((9250000, 0)),
        right_design_centre_nanometres: Some((-9250000, 0)),
        has_reference_parallax_correction: false,
        is_eos_r5c: false,
        left_calibration_shift_nanometres: (0, 0),
        right_calibration_shift_nanometres: (0, 0),
        baseline_millimetres: f64::from_bits(0x404E000000000000),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 1024,
        frame_height_pixels: 540,
    }
}

/// `FactoryLensDefaults.CreateModel(FactoryLensDefaults.Rf52mmDualFisheye, 3840, 2160, sensorWidthMillimetres: 33.792)`.
pub(crate) fn design_52mm_3840x2160_sensor_33_792() -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_string(),
        is_single_fisheye: false,
        fov_degrees: f64::from_bits(0x4067C00000000000),
        distortion_percent_coefficients: DistortionCoefficients::new(&[
            f64::from_bits(0x3FD85657FB69984A),
            f64::from_bits(0xC01B706F69446738),
            f64::from_bits(0x4036D2DBF8B9BAA1),
            f64::from_bits(0xC04737549F94855E),
            f64::from_bits(0x4048C5C51DABE271),
            f64::from_bits(0xC0336064DC22AB26),
        ])
        .expect("six coefficients"),
        left_eye: FactoryEyeModel::new(f64::from_bits(0x40A73645D1745D17), f64::from_bits(0x4090E00000000000), f64::from_bits(0x408CB2A90ED875FB), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        right_eye: FactoryEyeModel::new(f64::from_bits(0x408B26E8BA2E8BA3), f64::from_bits(0x4090E00000000000), f64::from_bits(0x408CB2A90ED875FB), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x3FF0000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000), f64::from_bits(0x0000000000000000)),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: f64::from_bits(0x4040E5604189374C),
        sensor_height_millimetres: f64::from_bits(0x4033020C49BA5E35),
        left_design_centre_nanometres: Some((9250000, 0)),
        right_design_centre_nanometres: Some((-9250000, 0)),
        has_reference_parallax_correction: false,
        is_eos_r5c: false,
        left_calibration_shift_nanometres: (0, 0),
        right_calibration_shift_nanometres: (0, 0),
        baseline_millimetres: f64::from_bits(0x404E000000000000),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 3840,
        frame_height_pixels: 2160,
    }
}
