//! Port of the two command-line tests of tests/DoubleFish.Core.Tests/Calibration/ParallaxSidecarTests.cs
//! (`CliRequiresAnEnabledSidecarWhenExplicitlySelected`, `CliRefusesToAnalyzeParallaxOnTopOfSavedCalibration`).

use doublefish_core::api::{CalibrationSource, ConversionSettings, MediaInfo, ProjectionMode};
use doublefish_core::corrections::parallax_sidecar;
use doublefish_core::{CancellationToken, TimeSpan};

use super::synthetic_clip;
use super::test_support::{parse_conversion_options, usage_message, TemporaryDirectory};
use crate::commands::conversion_options;
use crate::CliError;

/// The clip information file EOS VR Utility writes beside a recording, with a parallax correction.
fn content(status: &str, result_code: i32, right_offset: &str) -> String {
    format!(
        "<VideoClip><Configuration><ParallaxCorrection>\n  <Status>{status}</Status><Result>{result_code}</Result><Version>1</Version><Frame>57</Frame>\n  <Param1>-100000.000</Param1><Param2>200000.000</Param2><Param3>{right_offset}</Param3><Param4>150000.000</Param4>\n  <Param5>210.000</Param5><Param6>150.000</Param6><Param7>1420.000</Param7><Param8>-230.000</Param8>\n</ParallaxCorrection></Configuration></VideoClip>"
    )
}

fn build_cli_settings(source: &MediaInfo, options: &[&str]) -> Result<ConversionSettings, CliError> {
    let arguments = parse_conversion_options(options).unwrap();
    conversion_options::build_settings(&arguments, source, TimeSpan::ZERO, &CancellationToken::none())
}

#[test]
fn cli_requires_an_enabled_sidecar_when_explicitly_selected() {
    for (status, result_code, enabled) in [(Some("ON"), 1, true), (Some("ON"), 2, true), (Some("OFF"), 2, false), (None, 2, false)] {
        let folder = TemporaryDirectory::new();
        let path = folder.file("source.mp4");
        std::fs::write(&path, synthetic_clip::mp4_with_default_lens_data()).unwrap();
        if let Some(status) = status {
            std::fs::write(format!("{path}.XML"), content(status, result_code, "50000")).unwrap();
        }

        let source = synthetic_clip::info(&path, synthetic_clip::FRAME_WIDTH, synthetic_clip::FRAME_HEIGHT);
        let ordinary = build_cli_settings(&source, &[]).unwrap();
        let factory = ordinary.lens_model.expect("a lens model");
        assert_eq!(CalibrationSource::ClipMetadata, factory.source);
        assert!(!factory.has_reference_parallax_correction);

        if enabled {
            let selected = build_cli_settings(&source, &["--calibration", "sidecar"]).unwrap();
            let expected = parallax_sidecar::read(&path, &factory, &CancellationToken::none()).unwrap();
            let expected = expected.expect("an enabled correction");
            assert_eq!(Some(expected.lens_model), selected.lens_model);
            assert_eq!(ProjectionMode::Precise, selected.projection);
        } else {
            let refusal = usage_message(build_cli_settings(&source, &["--calibration", "sidecar"]));
            assert!(refusal.contains("enabled parallax correction saved beside the clip"), "{refusal}");
        }
    }
}

#[test]
fn cli_refuses_to_analyze_parallax_on_top_of_saved_calibration() {
    let folder = TemporaryDirectory::new();
    let source =
        synthetic_clip::info(&folder.file("missing.CRM"), synthetic_clip::FRAME_WIDTH, synthetic_clip::FRAME_HEIGHT);
    let refusal = usage_message(build_cli_settings(&source, &["--calibration", "sidecar", "--auto-parallax"]));
    assert!(refusal.contains("cannot be combined with --auto-parallax"), "{refusal}");
}
