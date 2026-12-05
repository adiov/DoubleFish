//! Port of tests/DoubleFish.Core.Tests/Calibration/RawBayerAnalysisTests.cs.

use crate::color::tests::temporary_directory::TemporaryDirectory;
use crate::corrections::raw_bayer_analysis;
use crate::support::cmath;
use crate::CancellationToken;

#[test]
fn uses_only_green_sites_in_the_active_area_across_strip_boundaries() {
    let folder = TemporaryDirectory::new();
    let path = folder.file_text("frame.dng");
    std::fs::write(&path, build_bayer_dng()).unwrap();
    let token = CancellationToken::none();

    let proxy = raw_bayer_analysis::try_read(&path, 4, 4, 2, 2, &token).unwrap();

    let proxy = proxy.expect("a proxy");
    let expected: Vec<f32> = [100, 116, 164, 180].iter().map(|value| cmath::ln(1.0 + f64::from(*value) / 16.0) as f32).collect();
    assert_eq!(expected, proxy);
    assert!(raw_bayer_analysis::try_read(&path, 6, 4, 2, 2, &token).unwrap().is_none());
}

fn build_bayer_dng() -> Vec<u8> {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 6;
    const ROWS_PER_STRIP: u32 = 3;
    const BYTES_PER_STRIP: u32 = WIDTH * ROWS_PER_STRIP * 2;
    const FIELD_COUNT: u32 = 12;
    const AREA_OFFSET: u32 = 8 + 2 + FIELD_COUNT * 12 + 4;
    const STRIP_OFFSETS_OFFSET: u32 = AREA_OFFSET + 16;
    const BYTE_COUNTS_OFFSET: u32 = STRIP_OFFSETS_OFFSET + 8;
    const PIXEL_OFFSET: u32 = BYTE_COUNTS_OFFSET + 8;

    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(&0x4949_u16.to_le_bytes());
    bytes.extend_from_slice(&42_u16.to_le_bytes());
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    bytes.extend_from_slice(&(FIELD_COUNT as u16).to_le_bytes());
    let mut tag = |field: u16, r#type: u16, count: u32, value: u32| {
        bytes.extend_from_slice(&field.to_le_bytes());
        bytes.extend_from_slice(&r#type.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    };
    tag(256, 4, 1, WIDTH);
    tag(257, 4, 1, HEIGHT);
    tag(258, 3, 1, 16);
    tag(259, 3, 1, 1);
    tag(262, 3, 1, 32803);
    tag(273, 4, 2, STRIP_OFFSETS_OFFSET);
    tag(277, 3, 1, 1);
    tag(278, 4, 1, ROWS_PER_STRIP);
    tag(279, 4, 2, BYTE_COUNTS_OFFSET);
    tag(33421, 3, 2, 0x0002_0002);
    tag(33422, 1, 4, 0x0201_0100);
    tag(50829, 4, 4, AREA_OFFSET);
    bytes.extend_from_slice(&0_u32.to_le_bytes());

    // Odd crop origin, so green phase relative to the cropped frame
    // must come from the sensor's pattern and the active-area offsets.
    for value in [1_u32, 1, 5, 5, PIXEL_OFFSET, PIXEL_OFFSET + BYTES_PER_STRIP, BYTES_PER_STRIP, BYTES_PER_STRIP] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let active_green = (1..5).contains(&x) && (1..5).contains(&y) && (x + y) % 2 == 1;
            let value = if active_green { 100 + (y - 1) / 2 * 64 + (x - 1) / 2 * 16 } else { 30_000 };
            bytes.extend_from_slice(&(value as u16).to_le_bytes());
        }
    }

    bytes
}
