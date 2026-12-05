//! Port of tests/DoubleFish.Core.Tests/Calibration/RawFrameMetadataTests.cs.
//!
//! The assertions on the white balance gains need the `color` feature (see `raw_frame_metadata.rs`).

use crate::calibration::raw_frame_metadata::parse_sample;

fn header(record: &mut [u8], key: u32) {
    let length = record.len() as u32;
    u32_to(record, 0, length);
    u32_to(record, 4, key);
}

fn u32_to(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn u16_to(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn decodes_versioned_exposure_and_white_balance_records() {
    const SETTINGS_LENGTH: usize = 108;
    let mut sample = vec![0_u8; 40 + 20 + SETTINGS_LENGTH + 228];
    let exposure = &mut sample[..40];
    header(exposure, 5);
    u32_to(exposure, 0x14, 0x8000_0640);
    u32_to(exposure, 0x18, 2);
    u32_to(exposure, 0x20, 0x64000);
    exposure[0x26] = 1;

    let white = &mut sample[40..60];
    header(white, 0x0400_0006);
    u16_to(white, 0x10, 5600);

    let settings = &mut sample[60..60 + SETTINGS_LENGTH];
    header(settings, 0x0400_0007);
    settings[0x67] = 1;
    u32_to(settings, 0x68, 3200);

    let image = &mut sample[60 + SETTINGS_LENGTH..];
    header(image, 0x0401_0008);
    let gains: [u16; 8] = [260, 220, 240, 237, 139, 397, 239, 235];
    for (i, gain) in gains.iter().enumerate() {
        u16_to(image, 0x50 + i * 2, *gain);
    }

    let metadata = parse_sample(&sample, false).expect("metadata");

    assert_eq!(Some(800), metadata.iso_speed);
    assert_eq!(Some(5600), metadata.color_temperature_kelvin);
    assert_eq!(Some(16000), metadata.dynamic_range_tenths_percent);
    assert_eq!(Some(36), metadata.range_index());
    assert_eq!(Some(3200), metadata.base_iso);
    let wb = metadata.white_balance.expect("white balance");
    assert_eq!(139, wb.tungsten_red);
    assert_eq!(235, wb.daylight_blue);
    #[cfg(feature = "color")]
    {
        assert_eq!(1109.0 / 1024.0, wb.as_shot_gains().red);
        assert_eq!(950.0 / 1024.0, wb.as_shot_gains().blue);
    }
    assert!(parse_sample(&sample[..sample.len() - 1], false).is_none());
}

#[test]
fn decodes_linear_sensor_color_data_and_calibrated_whites() {
    for (version, shot, daylight_index, tungsten) in [(33_u16, 0x55_usize, 0x96_usize, 0xa5_usize), (64, 0x69, 0x6e, 0x7d), (65, 0x69, 0x6e, 0x7d)] {
        const TIFF_OFFSET: usize = 20;
        const COLOR_DATA_OFFSET: usize = 40;
        let mut sample = vec![0_u8; TIFF_OFFSET + COLOR_DATA_OFFSET + 2 * (tungsten + 4)];
        header(&mut sample, 0x0101_0008);
        let tiff = &mut sample[TIFF_OFFSET..];
        u16_to(tiff, 0, 0x4949);
        u16_to(tiff, 2, 42);
        u32_to(tiff, 4, 8);
        u16_to(tiff, 8, 1);
        u16_to(tiff, 10, 0x4001);
        u16_to(tiff, 12, 3);
        u32_to(tiff, 14, (tungsten + 4) as u32);
        u32_to(tiff, 18, COLOR_DATA_OFFSET as u32);
        u16_to(tiff, COLOR_DATA_OFFSET, version);
        let mut put_color = |word_offset: usize, red: u16, blue: u16| {
            let channel = TIFF_OFFSET + COLOR_DATA_OFFSET + 2 * word_offset;
            u16_to(&mut sample, channel, red);
            u16_to(&mut sample, channel + 6, blue);
        };
        put_color(shot, 2000, 1350);
        put_color(daylight_index, 1840, 1600);
        put_color(tungsten, 1320, 2350);

        let white = parse_sample(&sample, false).and_then(|metadata| metadata.white_balance).expect("white balance");
        // Without the `color` feature the gains (`RawWhiteBalanceGains`, `RawWhiteBalance`) do not exist.
        #[cfg(not(feature = "color"))]
        let _ = white;
        #[cfg(feature = "color")]
        {
            use crate::color::raw_white_balance::{self, LinearSensorTint};

            assert_eq!(2000.0 / 1024.0, white.as_shot_gains().red);
            assert_eq!(1350.0 / 1024.0, white.as_shot_gains().blue);
            let daylight =
                raw_white_balance::from_linear_sensor_kelvin(&white, 5200, 0.0, LinearSensorTint::default()).expect("daylight");
            assert_eq!(1840.0 / 1024.0, daylight.red);
            assert_eq!(1600.0 / 1024.0, daylight.blue);
            assert_eq!((36, 1.0_f32 / 3.0), crate::color::raw_exposure::resolve_linear(800, Some(1000), 36, 0.0, None).unwrap());
        }

        sample[TIFF_OFFSET + COLOR_DATA_OFFSET] = 63;
        assert!(parse_sample(&sample, false).is_none());
    }
}
