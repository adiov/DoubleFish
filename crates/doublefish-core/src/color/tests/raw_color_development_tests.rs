//! Port of tests/DoubleFish.Core.Tests/Color/RawColorDevelopmentTests.cs.

use crate::api::{
    MediaInfo, Rational, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, RawWhiteBalanceSample,
};
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_frame_metadata::RawWhiteBalanceMetadata;
use crate::color::raw_color_development::{DevelopmentError, RawColorDevelopment, RawWhiteBalanceGains};
use crate::color::{raw_transfer, raw_white_balance};
use crate::{CancellationToken, TimeSpan};

#[test]
fn gamma_menu_follows_the_selected_gamut() {
    assert_eq!(
        [RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt709, RawGamma::WideDr, RawGamma::Dci],
        RawDevelopmentSettings::get_gamma_choices(RawColorSpace::CinemaGamut)
    );
    assert_eq!(
        [RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt2020, RawGamma::WideDr, RawGamma::Pq, RawGamma::Hlg],
        RawDevelopmentSettings::get_gamma_choices(RawColorSpace::Bt2020)
    );
    assert_eq!(
        [RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Dci],
        RawDevelopmentSettings::get_gamma_choices(RawColorSpace::DciP3)
    );
    assert_eq!(
        [RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt709, RawGamma::WideDr, RawGamma::Cmt709, RawGamma::Canon709],
        RawDevelopmentSettings::get_gamma_choices(RawColorSpace::Bt709)
    );

    let settings = RawDevelopmentSettings { color_space: RawColorSpace::DciP3, gamma: RawGamma::Bt709, ..Default::default() };
    assert!(settings.validate().iter().any(|problem| problem.field == "Gamma"));
}

#[test]
fn developed_tags_match_the_gamut_gamma_and_range() {
    for (color_space, gamma, range, primaries, transfer) in [
        (RawColorSpace::CinemaGamut, RawGamma::CanonLog2, "pc", None, None),
        (RawColorSpace::Bt709, RawGamma::WideDr, "tv", Some("bt709"), Some("bt709")),
        (RawColorSpace::Bt709, RawGamma::Cmt709, "tv", Some("bt709"), Some("bt709")),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, "pc", Some("bt2020"), Some("bt709")),
        (RawColorSpace::Bt2020, RawGamma::Pq, "pc", Some("bt2020"), Some("smpte2084")),
        (RawColorSpace::Bt2020, RawGamma::Hlg, "pc", Some("bt2020"), Some("arib-std-b67")),
        (RawColorSpace::DciP3, RawGamma::Dci, "pc", Some("smpte431"), Some("smpte428")),
    ] {
        let source = MediaInfo {
            path: "test.CRM".to_string(),
            width: 8192,
            height: 4320,
            frame_rate: Rational::new(60000, 1001),
            duration: TimeSpan::ZERO,
            pixel_format: String::new(),
            video_codec: "craw".to_string(),
            bit_depth: 12,
            has_audio: false,
            ..Default::default()
        };
        let tagged = RawColorDevelopment::get_developed_media_info(
            &source,
            &RawDevelopmentSettings { color_space, gamma, ..Default::default() },
        );

        assert_eq!(Some(range), tagged.color_range.as_deref());
        assert_eq!(primaries, tagged.color_primaries.as_deref());
        assert_eq!(transfer, tagged.color_transfer.as_deref());
        assert_eq!(
            Some(if color_space == RawColorSpace::Bt2020 { "bt2020nc" } else { "bt709" }),
            tagged.color_matrix.as_deref()
        );
    }
}

#[test]
fn encodes_black_at_the_selected_gamma_code() {
    for (gamma, expected_ten_bit_code) in [
        (RawGamma::CanonLog2, 95),
        (RawGamma::CanonLog3, 128),
        (RawGamma::Bt709, 0),
        (RawGamma::WideDr, 0),
        (RawGamma::Dci, 0),
    ] {
        let mut frame = [0_u8; 6];
        let settings = RawDevelopmentSettings { gamma, ..Default::default() };
        develop(&settings, &mut frame, None, None);

        for channel in channels(&frame) {
            let code = f64::from(channel) / 65535.0 * 1023.0;
            let expected = f64::from(expected_ten_bit_code);
            assert!(code >= expected - 0.5 && code <= expected + 0.5, "{gamma:?}: {code}");
        }
    }
}

#[test]
fn brightness_and_iso_are_applied_together_before_encoding() {
    let mut frame = pixel(4096, 4096, 4096);
    let settings = RawDevelopmentSettings {
        color_space: RawColorSpace::Bt709,
        gamma: RawGamma::CanonLog2,
        brightness_stops: 1.0,
        iso_speed: Some(1600),
        ..Default::default()
    };
    develop(&settings, &mut frame, Some(800), None);

    let expected = i32::from(raw_transfer::encode_scene(4096.0 / 65535.0 * 4.0 / 0.9, RawGamma::CanonLog2, true, false));
    for channel in channels(&frame) {
        assert!((expected - 1..=expected + 1).contains(&i32::from(channel)), "{channel} against {expected}");
    }
}

#[test]
fn white_balance_sample_corrects_the_same_colour_at_another_frame() {
    let mut frame = pixel(16000, 8000, 4000);
    let point = RawWhiteBalanceSample::new(0.5, 0.5, 0);
    let measured = RawColorDevelopment::measure_white_balance(&frame, 1, 1, point).unwrap();
    let settings = RawDevelopmentSettings {
        color_space: RawColorSpace::Bt709,
        gamma: RawGamma::Bt709,
        white_balance: RawWhiteBalanceMode::Click,
        click_white_balance: Some(point),
        ..Default::default()
    };
    RawColorDevelopment::create(&settings, None, None, Some(measured), None)
        .unwrap()
        .apply(&mut frame, 1, 1, &CancellationToken::none())
        .unwrap();

    let channels = channels(&frame);
    assert!(channels[1] > 8000);
    assert_eq!(channels[1], channels[0]);
    assert_eq!(channels[1], channels[2]);
}

#[test]
fn bayer_eyedropper_samples_the_active_area_at_an_odd_origin() {
    for red_plane in 0..4 {
        const STRIDE: usize = 28;
        const BLACK: i32 = 512;
        let mut mosaic = vec![0_u16; STRIDE * STRIDE];
        for y in 3..24 {
            for x in 3..24 {
                let plane = (((y & 1) << 1) | (x & 1)) as i32;
                let signal = if plane == red_plane {
                    200
                } else if plane == 3 - red_plane {
                    800
                } else {
                    400
                };
                mosaic[y * STRIDE + x] = (BLACK + signal) as u16;
            }
        }

        let linear: Vec<u16> = (0..4096).map(|value| value as u16).collect();
        let gains = raw_white_balance::measure_click(
            &mosaic,
            STRIDE as i32,
            (3, 3, 21, 21),
            red_plane,
            &linear,
            BLACK,
            RawWhiteBalanceSample::new(1.0, 0.0, 0),
        )
        .unwrap();

        assert_eq!(RawWhiteBalanceGains::new(2.0, 1.0, 0.5), gains);
    }
}

#[test]
fn r5c_click_white_balance_uses_aligned_bayer_and_original_gain_rounding() {
    for (red_signal, green_signal1, green_signal2, blue_signal, red, green, blue) in [
        (16383_u16, 517_u16, 526_u16, 448_u16, 0, 1024, 35394),
        (710, 709, 705, 713, 1013, 1024, 998),
        (448, 11395, 15527, 16383, 43, 1024, 835),
        (448, 448, 448, 448, 34952, 65535, 35394),
    ] {
        const STRIDE: usize = 36;
        let mut mosaic = vec![4_u16; STRIDE * STRIDE];
        for y in 4..24 {
            for x in 4..24 {
                mosaic[y * STRIDE + x] = ((y & 1) * 2 + (x & 1)) as u16;
            }
        }

        let linear = [red_signal, green_signal1, green_signal2, blue_signal, 512];
        let metadata = white_balance_metadata(240, 237, 240, 237, 0, 0, 0, 0);
        let expected =
            RawWhiteBalanceGains::new(f64::from(red) / 1024.0, f64::from(green) / 1024.0, f64::from(blue) / 1024.0);
        assert_eq!(
            Some(expected),
            raw_white_balance::from_r5c_click(
                &mosaic,
                STRIDE as i32,
                (2, 2, 32, 32),
                &linear,
                &metadata,
                RawWhiteBalanceSample::new(12.0 / 32.0, 12.0 / 32.0, 0)
            )
            .unwrap()
        );
        assert_eq!(
            Some(expected),
            raw_white_balance::from_r5c_click(
                &mosaic,
                STRIDE as i32,
                (2, 2, 32, 32),
                &linear,
                &metadata,
                RawWhiteBalanceSample::new(13.0 / 32.0, 13.0 / 32.0, 0)
            )
            .unwrap()
        );
    }
}

#[test]
fn r5c_click_white_balance_preserves_measured_gains_above_the_linear_toe() {
    for (red_code, first_green, second_green, blue_code, red_gain, blue_gain) in
        [(1163_u16, 1085_u16, 1088_u16, 963_u16, 910, 1267), (1646, 1574, 1567, 1412, 914, 1310)]
    {
        const STRIDE: usize = 20;
        let codes = [red_code, first_green, second_green, blue_code];
        let mut mosaic = vec![0_u16; STRIDE * STRIDE];
        for y in 0..STRIDE {
            for x in 0..STRIDE {
                mosaic[y * STRIDE + x] = codes[2 * (y & 1) + (x & 1)];
            }
        }

        let metadata = white_balance_metadata(240, 237, 240, 237, 0, 0, 0, 0);
        let sample = RawWhiteBalanceSample::new(0.5, 0.5, 0);
        let expected = RawWhiteBalanceGains::new(f64::from(red_gain) / 1024.0, 1.0, f64::from(blue_gain) / 1024.0);
        assert_eq!(
            Some(expected),
            raw_white_balance::from_r5c_click(
                &mosaic,
                STRIDE as i32,
                (0, 0, STRIDE as i32, STRIDE as i32),
                RawCalibrationTables::r5c_click_response(true),
                &metadata,
                sample
            )
            .unwrap()
        );
    }
}

#[test]
fn r5c_kelvin_locus_uses_the_recorded_calibration_whites() {
    for (kelvin, shift, red, blue) in [
        (3200, 0.0, 166, 377),
        (5600, 0.0, 242, 236),
        (8000, 0.0, 280, 196),
        (5600, -10.0, 196, 176),
        (5600, 10.0, 297, 315),
        (5600, 0.3, 242, 236),
        (5600, -0.3, 239, 232),
        (6200, 1.3, 259, 228),
        (6200, -1.3, 245, 214),
    ] {
        let primaries = white_balance_metadata(240, 237, 240, 237, 139, 397, 239, 235);
        let gains = raw_white_balance::from_r5c_kelvin(&primaries, kelvin, shift);

        let gains = gains.expect("gains");
        assert_eq!(f64::from(red * 1024 / 240) / 1024.0, gains.red, "{kelvin} K, shift {shift}");
        assert_eq!(1.0, gains.green);
        assert_eq!(f64::from(blue * 1024 / 237) / 1024.0, gains.blue, "{kelvin} K, shift {shift}");
    }
}

#[test]
fn pushing_the_white_balance_temperature_warms_the_image() {
    let mut frame = pixel(8000, 8000, 8000);
    let settings = RawDevelopmentSettings {
        color_space: RawColorSpace::Bt709,
        gamma: RawGamma::Bt709,
        white_balance: RawWhiteBalanceMode::Custom,
        color_temperature_kelvin: 7500,
        ..Default::default()
    };
    develop(&settings, &mut frame, None, Some(5500));

    let channels = channels(&frame);
    assert!(channels[0] > channels[2]);
}

#[test]
fn rejects_settings_the_developer_cannot_apply() {
    let settings = RawDevelopmentSettings { correct_chromatic_aberration: true, iso_speed: Some(1600), ..Default::default() };
    let Err(DevelopmentError::Api(crate::api::Error::InvalidSettings { problems })) =
        RawColorDevelopment::create(&settings, None, None, None, None)
    else {
        panic!("the settings were not rejected with InvalidSettings");
    };

    assert!(problems.iter().any(|problem| problem.field == "CorrectChromaticAberration"));
    assert!(problems.iter().any(|problem| problem.field == "IsoSpeed"));
}

fn develop(
    settings: &RawDevelopmentSettings,
    frame: &mut [u8],
    shooting_iso: Option<i32>,
    shooting_color_temperature: Option<i32>,
) {
    RawColorDevelopment::create(settings, shooting_iso, shooting_color_temperature, None, None)
        .unwrap()
        .apply(frame, 1, 1, &CancellationToken::none())
        .unwrap();
}

fn pixel(red: u16, green: u16, blue: u16) -> [u8; 6] {
    let mut frame = [0_u8; 6];
    frame[0..2].copy_from_slice(&red.to_le_bytes());
    frame[2..4].copy_from_slice(&green.to_le_bytes());
    frame[4..6].copy_from_slice(&blue.to_le_bytes());
    frame
}

fn channels(frame: &[u8]) -> Vec<u16> {
    frame.chunks_exact(2).map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]])).collect()
}

/// `new RawWhiteBalanceMetadata(...)`, in the order of the C# record's parameters.
#[allow(clippy::too_many_arguments)]
fn white_balance_metadata(
    current_red: u16,
    current_blue: u16,
    baked_red: u16,
    baked_blue: u16,
    tungsten_red: u16,
    tungsten_blue: u16,
    daylight_red: u16,
    daylight_blue: u16,
) -> RawWhiteBalanceMetadata {
    RawWhiteBalanceMetadata {
        current_red,
        current_blue,
        baked_red,
        baked_blue,
        tungsten_red,
        tungsten_blue,
        daylight_red,
        daylight_blue,
    }
}
