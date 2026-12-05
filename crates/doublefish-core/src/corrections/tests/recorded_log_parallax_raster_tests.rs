//! Port of tests/DoubleFish.Core.Tests/Calibration/RecordedLogParallaxRasterTests.cs.

use crate::corrections::{parallax_descriptor, recorded_log_parallax_raster};
use crate::CancellationToken;

#[test]
fn measured_display_luma_matches_the_synthetic_exposure_and_chroma_witness() {
    // Two rows of planar 4:2:2 chosen from an independently generated exposure/chroma chart.
    let planes: [u16; 64] = [
        377, 281, 87, 70, 190, 242, 704, 854, 1013, 974, 952, 899, 635, 609, 669, 593,
        954, 924, 383, 443, 436, 353, 80, 72, 941, 999, 37, 3, 422, 310, 1002, 971,
        549, 838, 37, 475, 970, 188, 145, 478, 472, 602, 257, 82, 226, 1017, 1023, 54,
        2, 906, 323, 258, 283, 117, 867, 614, 100, 547, 127, 650, 937, 436, 517, 362,
    ];
    let expected_display: [u8; 96] = [
        0, 219, 68, 0, 195, 17, 245, 0, 236, 242, 0, 233, 0, 147, 0, 0, 167, 0, 0, 255, 27, 0, 255, 102,
        0, 255, 255, 0, 255, 255, 0, 255, 0, 0, 255, 0, 255, 0, 0, 255, 0, 0, 255, 183, 200, 250, 157, 177,
        0, 255, 235, 0, 255, 206, 164, 0, 203, 184, 0, 218, 0, 233, 0, 0, 215, 0, 128, 0, 0, 123, 0, 0,
        255, 232, 0, 255, 249, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 255, 0, 0, 255, 0,
    ];

    let input: Vec<u8> = planes.iter().flat_map(|word| word.to_le_bytes()).collect();
    let actual = recorded_log_parallax_raster::convert_to_luma(&input, 16, 2, &CancellationToken::none()).unwrap();

    assert_eq!(expected_display.len() / 3, actual.len());
    for (pixel, actual) in actual.iter().enumerate() {
        let channel = 3 * pixel;
        assert_eq!(
            parallax_descriptor::linear_luma(
                i32::from(expected_display[channel]),
                i32::from(expected_display[channel + 1]),
                i32::from(expected_display[channel + 2])
            ),
            *actual,
            "pixel {pixel}"
        );
    }
}
