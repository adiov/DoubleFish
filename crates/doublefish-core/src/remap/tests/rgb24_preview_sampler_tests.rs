//! Port of tests/DoubleFish.Core.Tests/Remap/Rgb24PreviewSamplerTests.cs.

use crate::remap::rgb24_preview_sampler::{self, Rgb24PreviewSample};
use crate::CancellationToken;

#[test]
fn matches_reference_rgb24_at_subpixel_positions_source_edges_and_mask() {
    for sequential_playback in [false, true] {
        const WIDTH: usize = 8;
        const HEIGHT: usize = 6;
        const OUTPUT_WIDTH: i32 = 8;
        let mut source = vec![0_u8; WIDTH * HEIGHT * 3];
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let pixel = (row * WIDTH + column) * 3;
                source[pixel] = ((29 * column + 13 * row) % 256) as u8;
                source[pixel + 1] = ((row / 3 % 2) * 255) as u8;
                source[pixel + 2] = (((row + column) % 2) * 255) as u8;
            }
        }

        let positions = [
            Rgb24PreviewSample::new(0.125, 0.375, 1.0),
            Rgb24PreviewSample::new(0.5, 0.5, 1.0),
            Rgb24PreviewSample::new(0.500001, 0.5, 1.0),
            Rgb24PreviewSample::new(1.375, 1.31, 1.0),
            Rgb24PreviewSample::new(1.5, 1.5, 1.0),
            Rgb24PreviewSample::new(2.299, 2.1, 1.0),
            Rgb24PreviewSample::new(4.125, 2.125, 0.385),
            Rgb24PreviewSample::new(1.375, 5.72, 0.99999),
            Rgb24PreviewSample::new(8.1, 6.1, 1.0),
            Rgb24PreviewSample::new(-0.125, 2.3, 1.0),
            Rgb24PreviewSample::new(7.8, 2.75, 1.0),
            Rgb24PreviewSample::new(7.5, 5.5, 1.0),
            Rgb24PreviewSample::new(3.0, 4.0, 0.0),
            Rgb24PreviewSample::new(3.75, 3.0, 0.5),
            Rgb24PreviewSample::new(4.0, 3.0, 1.0),
            Rgb24PreviewSample::new(6.875, 0.125, 1.0),
        ];

        // Captured from the Canon 1.11 AVX2 RGB24 worker using this synthetic frame and map.
        let expected: [u8; 48] = [
            12, 0, 209, 29, 0, 255, 29, 0, 254, 60, 0, 228,
            42, 0, 0, 69, 0, 97, 47, 0, 42, 118, 254, 254,
            0, 255, 0, 30, 0, 120, 237, 63, 240, 12, 255, 0,
            0, 0, 0, 64, 63, 63, 134, 127, 127, 187, 0, 37,
        ];
        let mut output = vec![0xAB_u8; expected.len()];

        rgb24_preview_sampler::resample(
            &source,
            WIDTH as i32,
            HEIGHT as i32,
            &positions,
            OUTPUT_WIDTH,
            &mut output,
            &CancellationToken::none(),
            sequential_playback,
        )
        .unwrap();

        assert_eq!(expected.as_slice(), output.as_slice());
    }
}
