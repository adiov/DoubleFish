//! Port of tests/DoubleFish.Core.Tests/Calibration/EosVrClipSidecarTests.cs.

use crate::api::{
    LensMaskMode, MediaInfo, Rational, RawColorSpace, RawDevelopmentCapabilities, RawDevelopmentSettings, RawGamma,
    RawWhiteBalanceMode, RawWhiteBalanceSample, Rotation, TheaterCrop, Timecode, VideoOutputLayout,
};
use crate::calibration::tests::synthetic_clip;
use crate::corrections::{eos_vr_clip_sidecar, StabilizationStrength};
use crate::support::dotnet_xml::XElement;
use crate::TimeSpan;

#[test]
fn reads_inclusive_sidecar_trim_across_a_drop_frame_minute() {
    for (start, end, first, after_last) in [
        ("00:29:00:04", "00:29:00:05", Some(3), Some(5)),
        ("00:28:59:57", "00:28:59:57", None, Some(1)),
        ("00:28:59:57", "00:29:00:20", None, None),
    ] {
        let clip = MediaInfo {
            start_timecode: Some(Timecode::new(0, 28, 59, 57, true).unwrap()),
            frame_rate: Rational::new(60000, 1001),
            reported_video_frame_count: Some(20),
            ..synthetic_clip::info("camera.mp4", 3840, 2160)
        };
        let configuration = XElement::parse(&format!(
            "<Configuration><TotalFrames>20</TotalFrames><InPoint>{start}</InPoint><OutPoint>{end}</OutPoint></Configuration>"
        ))
        .unwrap();
        let frame_time = |index: Option<i32>| index.map(|frame| TimeSpan::from_seconds(f64::from(frame) / clip.frame_rate_fps()));

        let trim = eos_vr_clip_sidecar::read_trim(Some(&configuration), &clip);

        let trim = trim.expect("a trim range");
        assert_eq!(frame_time(first), trim.r#in);
        assert_eq!(frame_time(after_last), trim.out);
        assert!(eos_vr_clip_sidecar::read_trim(
            Some(&configuration),
            &MediaInfo { reported_video_frame_count: Some(21), ..clip.clone() }
        )
        .is_none());
    }
}

#[test]
fn reads_independent_masks_and_horizon_switches() {
    let configuration = XElement::parse(
        "<Configuration>\n  <LensMask>OFF</LensMask><LensMask3DSBS>ON</LensMask3DSBS>\n  <HorizontalCorrection><Tilt>ON</Tilt><Roll>unknown</Roll></HorizontalCorrection>\n</Configuration>",
    )
    .unwrap();

    assert_eq!(
        (Some(LensMaskMode::HardEdge), Some(LensMaskMode::Feathered)),
        eos_vr_clip_sidecar::read_lens_masks(Some(&configuration))
    );
    assert_eq!((Some(true), None), eos_vr_clip_sidecar::read_automatic_horizon(Some(&configuration)));
}

#[test]
fn converts_saved_horizon_tenths_and_theater_crop() {
    let configuration = XElement::parse(
        "<Configuration>\n  <ManualHorizontalCorrection><Pan>123</Pan><Tilt>-45</Tilt><Roll>67</Roll></ManualHorizontalCorrection>\n  <ExportFormat>3DSBS</ExportFormat><Crop>8_9</Crop>\n</Configuration>",
    )
    .unwrap();

    assert_eq!(Some(Rotation::new(-12.3, -4.5, 6.7)), eos_vr_clip_sidecar::read_manual_horizon(Some(&configuration)));
    assert_eq!(
        (Some(VideoOutputLayout::StereoTheater), Some(TheaterCrop::Tall)),
        eos_vr_clip_sidecar::read_video_layout(Some(&configuration))
    );
}

#[test]
fn reads_saved_r5c_image_only_stabilization() {
    for (status, mode, detection, expected) in [
        ("ON", "1", "1", Some(StabilizationStrength::PrioritizeStability)),
        ("ON", "2", "1", Some(StabilizationStrength::Standard)),
        ("OFF", "1", "1", None),
        ("ON", "1", "2", None),
    ] {
        let configuration = XElement::parse(&format!(
            "<Configuration><ImageStabilization>\n  <Status>{status}</Status><Mode>{mode}</Mode><Mode2>{detection}</Mode2>\n</ImageStabilization></Configuration>"
        ))
        .unwrap();

        assert_eq!(expected, eos_vr_clip_sidecar::read_stabilization_strength(Some(&configuration)));
    }
}

#[test]
fn reads_raw_development_with_recording_capabilities() {
    let configuration = XElement::parse(
        "<Configuration><RAWDevParams>\n  <WBSetting>Custom</WBSetting><ColorTemperature>5600</ColorTemperature><WBShift>-1.3</WBShift>\n  <Exposure>0.75</Exposure><ColorSpace>BT.2020</ColorSpace><Gamma>PQ</Gamma>\n  <ISOSetting>Custom</ISOSetting><ISOSpeed>1600</ISOSpeed>\n  <Sharpness2><Status>ON</Status><Strength>7</Strength><Fineness>6</Fineness><Threshold>4</Threshold></Sharpness2>\n  <Noise>2</Noise><ChromaticAberration>ON</ChromaticAberration><PeripheralIllumination>ON</PeripheralIllumination>\n</RAWDevParams></Configuration>",
    )
    .unwrap();
    let capabilities = RawDevelopmentCapabilities {
        available: true,
        custom_iso: true,
        sharpness: true,
        noise_reduction: true,
        peripheral_illumination: true,
        ..RawDevelopmentCapabilities::default()
    };
    let defaults = RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() };
    let expected = RawDevelopmentSettings {
        color_space: RawColorSpace::Bt2020,
        gamma: RawGamma::Pq,
        white_balance: RawWhiteBalanceMode::Custom,
        color_temperature_kelvin: 5600,
        white_balance_shift: -1.3,
        brightness_stops: 0.75,
        iso_speed: Some(1600),
        sharpness_enabled: true,
        sharpness_strength: 7,
        sharpness_fineness: 6,
        sharpness_threshold: 4,
        noise_reduction: 2,
        correct_peripheral_illumination: true,
        ..defaults.clone()
    };

    let source = synthetic_clip::info("camera.crm", 8192, 4320);
    assert_eq!(Some(expected), eos_vr_clip_sidecar::read_raw_development(Some(&configuration), &source, &defaults, capabilities));
    assert!(eos_vr_clip_sidecar::read_raw_development(
        Some(&configuration),
        &source,
        &defaults,
        RawDevelopmentCapabilities::default()
    )
    .is_none());
}

#[test]
fn ignores_out_of_range_raw_values_and_unsupported_gamma() {
    let configuration = XElement::parse(
        "<Configuration><RAWDevParams>\n  <WBSetting>Custom</WBSetting><ColorTemperature>16000</ColorTemperature><WBShift>NaN</WBShift>\n  <Exposure>Infinity</Exposure><ColorSpace>BT.709</ColorSpace><Gamma>PQ</Gamma>\n  <ISOSetting>Custom</ISOSetting><ISOSpeed>801</ISOSpeed><Noise>4</Noise>\n</RAWDevParams></Configuration>",
    )
    .unwrap();
    let capabilities =
        RawDevelopmentCapabilities { available: true, custom_iso: true, noise_reduction: true, ..RawDevelopmentCapabilities::default() };
    let defaults = RawDevelopmentSettings { color_temperature_kelvin: 4800, ..RawDevelopmentSettings::default() };

    let source = synthetic_clip::info("camera.crm", 8192, 4320);
    assert_eq!(
        Some(RawDevelopmentSettings { color_space: RawColorSpace::Bt709, ..defaults.clone() }),
        eos_vr_clip_sidecar::read_raw_development(Some(&configuration), &source, &defaults, capabilities)
    );
}

#[test]
fn reads_the_source_pixel_and_frame_for_sampled_white_balance() {
    let configuration = XElement::parse(
        "<Configuration><RAWDevParams>\n  <WBSetting>ClickWB</WBSetting><ClickWB><X>5326</X><Y>1861</Y><Frame>1</Frame></ClickWB>\n</RAWDevParams></Configuration>",
    )
    .unwrap();
    let source = MediaInfo { reported_video_frame_count: Some(2), ..synthetic_clip::info("camera.crm", 8192, 4320) };
    let capabilities =
        RawDevelopmentCapabilities { available: true, click_white_balance: true, ..RawDevelopmentCapabilities::default() };
    let defaults = RawDevelopmentSettings::default();

    let settings = eos_vr_clip_sidecar::read_raw_development(Some(&configuration), &source, &defaults, capabilities);
    assert_eq!(Some(RawWhiteBalanceMode::Click), settings.as_ref().map(|settings| settings.white_balance));
    assert_eq!(
        Some(RawWhiteBalanceSample::new(5326.5 / 8192.0, 1861.5 / 4320.0, 1)),
        settings.as_ref().and_then(|settings| settings.click_white_balance)
    );
    assert_eq!(
        Some(defaults.clone()),
        eos_vr_clip_sidecar::read_raw_development(
            Some(&configuration),
            &MediaInfo { reported_video_frame_count: Some(1), ..source.clone() },
            &defaults,
            capabilities
        )
    );
}
