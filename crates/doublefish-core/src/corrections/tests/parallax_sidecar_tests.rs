//! Port of tests/DoubleFish.Core.Tests/Calibration/ParallaxSidecarTests.cs.
//!
//! Not ported: `CliRequiresAnEnabledSidecarWhenExplicitlySelected` and
//! `CliRefusesToAnalyzeParallaxOnTopOfSavedCalibration` test `DoubleFish.Cli`
//! (`ConversionOptions.BuildSettingsAsync`), which is the crate `doublefish-cli`.

use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel};
use crate::calibration::tests::synthetic_clip::{self, BlockValues};
use crate::calibration::{factory_lens_model_builder, lens_data_block_parser};
use crate::color::tests::temporary_directory::TemporaryDirectory;
use crate::corrections::parallax_sidecar;
use crate::support::test_support::assert_equal_precision;
use crate::CancellationToken;

#[test]
fn replaces_offsets_about_the_design_centre_and_keeps_factory_roll() {
    for result_code in [1, 2] {
        let original = BlockValues { right_center_y: 11_000, right_roll: 1_250, ..BlockValues::default() };
        let corrected = BlockValues {
            left_x0: -100_000,
            left_y0: 200_000,
            right_x0: 50_000,
            right_y0: 150_000,
            left_lambda: 210,
            left_psi: 150,
            right_lambda: 1420,
            right_psi: -230,
            ..original.clone()
        };
        let factory = build(&original);
        let expected = build(&corrected);
        let folder = TemporaryDirectory::new();
        let path = folder.file_text("source.CRM");
        std::fs::write(format!("{path}.XML"), content("ON", result_code, "50000")).unwrap();

        let imported = parallax_sidecar::read(&path, &factory, &CancellationToken::none()).unwrap();

        let imported = imported.expect("an imported result");
        assert_eq!(result_code, imported.result_code);
        assert_eq!(Some(57), imported.source_frame);
        assert_eye(&expected.left_eye, &imported.lens_model.left_eye);
        assert_eye(&expected.right_eye, &imported.lens_model.right_eye);
        assert_eq!(factory.camera_tilt_degrees, imported.lens_model.camera_tilt_degrees);
        assert_eq!(factory.camera_roll_degrees, imported.lens_model.camera_roll_degrees);
    }
}

#[test]
fn ignores_disabled_or_invalid_correction() {
    for (status, result_code, right_offset) in
        [("OFF", 2, "50000"), ("ON", 0, "50000"), ("ON", 2, "NaN"), ("ON", 2, "1000001")]
    {
        let folder = TemporaryDirectory::new();
        let path = folder.file_text("source.CRM");
        std::fs::write(format!("{path}.XML"), content(status, result_code, right_offset)).unwrap();

        assert!(parallax_sidecar::read(&path, &build(&BlockValues::default()), &CancellationToken::none()).unwrap().is_none());
    }
}

#[test]
fn saved_disabled_result_can_seed_preview_optics() {
    let folder = TemporaryDirectory::new();
    let path = folder.file_text("source.CRM");
    std::fs::write(format!("{path}.XML"), content("OFF", 2, "50000")).unwrap();
    let factory = build(&BlockValues::default());
    let token = CancellationToken::none();

    let saved = parallax_sidecar::read_saved(&path, &factory, &token).unwrap();

    let saved = saved.expect("a saved result");
    assert!(!saved.enabled);
    assert_eq!(2, saved.result_code);
    assert!(saved.lens_model.has_reference_parallax_correction);
    assert_ne!(factory.right_eye.center_x_pixels, saved.lens_model.right_eye.center_x_pixels);
    assert!(parallax_sidecar::read(&path, &factory, &token).unwrap().is_none());
}

#[test]
fn ignores_missing_or_unsafe_xml() {
    let folder = TemporaryDirectory::new();
    let path = folder.file_text("source.CRM");
    let factory = build(&BlockValues::default());
    let token = CancellationToken::none();
    assert!(parallax_sidecar::read(&path, &factory, &token).unwrap().is_none());

    std::fs::write(
        format!("{path}.XML"),
        format!("<!DOCTYPE VideoClip [<!ENTITY nested 'bad'>]>{}", content("ON", 2, "50000")),
    )
    .unwrap();
    assert!(parallax_sidecar::read(&path, &factory, &token).unwrap().is_none());
}

fn build(values: &BlockValues) -> FactoryLensModel {
    let block = lens_data_block_parser::try_parse(&synthetic_clip::lens_data_block(values), &mut Vec::new())
        .expect("the block parses");
    factory_lens_model_builder::build(
        &block,
        synthetic_clip::LENS_NAME_39,
        f64::from(synthetic_clip::SENSOR_WIDTH_NANOMETRES),
        f64::from(synthetic_clip::SENSOR_HEIGHT_NANOMETRES),
        synthetic_clip::FRAME_WIDTH,
        synthetic_clip::FRAME_HEIGHT,
        CalibrationSource::ClipMetadata,
        Some(0.6),
        Some(-0.2),
    )
    .unwrap()
}

fn assert_eye(expected: &FactoryEyeModel, actual: &FactoryEyeModel) {
    assert_equal_precision(expected.center_x_pixels, actual.center_x_pixels, 9);
    assert_equal_precision(expected.center_y_pixels, actual.center_y_pixels, 9);
    assert_equal_precision(expected.yaw_degrees, actual.yaw_degrees, 9);
    assert_equal_precision(expected.pitch_degrees, actual.pitch_degrees, 9);
    assert_equal_precision(expected.roll_degrees, actual.roll_degrees, 9);
    assert_eq!(expected.radius_90_pixels, actual.radius_90_pixels);
    assert_eq!(expected.magnify_horizontal, actual.magnify_horizontal);
    assert_eq!(expected.magnify_vertical, actual.magnify_vertical);
}

fn content(status: &str, result_code: i32, right_offset: &str) -> String {
    format!(
        "<VideoClip><Configuration><ParallaxCorrection>\n  <Status>{status}</Status><Result>{result_code}</Result><Version>1</Version><Frame>57</Frame>\n  <Param1>-100000.000</Param1><Param2>200000.000</Param2><Param3>{right_offset}</Param3><Param4>150000.000</Param4>\n  <Param5>210.000</Param5><Param6>150.000</Param6><Param7>1420.000</Param7><Param8>-230.000</Param8>\n</ParallaxCorrection></Configuration></VideoClip>"
    )
}
