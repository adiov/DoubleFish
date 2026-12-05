//! Port of tests/DoubleFish.Core.Tests/Remap/YuvCodeTests.cs.
//!
//! The three `[CudaFact]` tests compare the CUDA kernel with the processor; the kernel's
//! replacement and its tests are in doublefish-gpu.

use super::dotnet_random::DotNetRandom;
use super::remap_test_support::{bytes_of, words_of};
use crate::remap::yuv_code;
use crate::remap::Error;
use crate::CancellationToken;

fn none() -> CancellationToken {
    CancellationToken::none()
}

/// `(int)Math.Round(value, MidpointRounding.AwayFromZero)`.
fn round_away(value: f64) -> i32 {
    value.round() as i32
}

fn convert_with(matrix: &[i64], red: i32, green: i32, blue: i32) -> (i32, i32, i32) {
    let rgb = bytes_of(&[green as u16, blue as u16, red as u16]);
    let mut yuv = vec![0_u8; 6];
    yuv_code::from_planar_rgb(&rgb, &mut yuv, 1, 1, matrix).unwrap();
    let codes = words_of(&yuv);
    assert!(codes.iter().all(|code| code & 63 == 0));
    (i32::from(codes[0] >> 6), i32::from(codes[1] >> 6), i32::from(codes[2] >> 6))
}

fn convert(red: u16, green: u16, blue: u16) -> (i32, i32, i32) {
    convert_with(yuv_code::bt709_full_range_10(), i32::from(red), i32::from(green), i32::from(blue))
}

fn matrix(matrix_coefficients: i32, full_range: bool) -> [i64; 12] {
    yuv_code::get_matrix(matrix_coefficients, full_range, false, false).unwrap()
}

fn exact(red: u16, green: u16, blue: u16) -> (f64, f64, f64) {
    let (r, g, b) = (f64::from(red) / 65535.0, f64::from(green) / 65535.0, f64::from(blue) / 65535.0);
    let y = (0.2126 * r) + (0.7152 * g) + (0.0722 * b);
    (1023.0 * y, (1023.0 * (b - y) / 1.8556) + 512.0, (1023.0 * (r - y) / 1.5748) + 512.0)
}

fn exact_for(matrix_coefficients: i32, full_range: bool, red: i32, green: i32, blue: i32) -> (f64, f64, f64) {
    let (kr, kg, kb) = if matrix_coefficients == 9 { (0.2627, 0.6780, 0.0593) } else { (0.2126, 0.7152, 0.0722) };
    let (r, g, b) = (f64::from(red) / 65535.0, f64::from(green) / 65535.0, f64::from(blue) / 65535.0);
    let y = (kr * r) + (kg * g) + (kb * b);
    let (luma, chroma, black) = if full_range { (1023.0, 1023.0, 0.0) } else { (876.0, 896.0, 64.0) };
    ((luma * y) + black, (chroma * (b - y) / (2.0 * (1.0 - kb))) + 512.0, (chroma * (r - y) / (2.0 * (1.0 - kr))) + 512.0)
}

#[test]
fn limited_range_conversion_can_reuse_the_rgb_frame_buffer() {
    let rgb_planes: [u16; 12] = [0, 65535, 16384, 41000, 0, 65535, 49152, 1056, 0, 65535, 3456, 62000];
    let mut rgb = bytes_of(&rgb_planes);
    let mut expected = vec![0_u8; rgb.len()];
    let matrix = matrix(1, false);

    yuv_code::from_planar_rgb(&rgb, &mut expected, 2, 2, &matrix).unwrap();
    yuv_code::from_planar_rgb_in_place(&mut rgb, 2, 2, &matrix).unwrap();

    assert_eq!(expected, rgb);
    let yuv = words_of(&rgb);
    assert_eq!(64 << 6, yuv[0]);
    assert_eq!(940 << 6, yuv[1]);
}

#[test]
fn symmetric_full_range_keeps_the_native_chroma_span() {
    let standard = matrix(1, true);
    let symmetric = yuv_code::get_matrix(1, true, false, true).unwrap();

    assert_eq!((575, 202, 797), convert_with(&standard, 65535, 32000, 0));
    assert_eq!((575, 203, 796), convert_with(&symmetric, 65535, 32000, 0));
}

#[test]
fn full_range_444_packs_native_chroma_and_rounding() {
    for left_align in [false, true] {
        const MAX: u16 = u16::MAX;
        // RGB endpoints and three synthetic values at luma, Cb and Cr rounding transitions.
        let planes: [u16; 24] = [
            0, MAX, 0, MAX, 0, 45717, 16896, 1753,
            0, MAX, 0, 0, MAX, 31852, 40914, 63477,
            0, MAX, MAX, 0, 0, 50383, 61546, 38513,
        ];
        let mut frame = bytes_of(&planes);

        yuv_code::from_planar_rgb_to_444(&mut frame, 4, 2, 1, true, &none(), left_align).unwrap();

        let mut expected: [u16; 24] = [
            0, 1023, 217, 732, 74, 714, 439, 219,
            512, 512, 395, 118, 1023, 396, 620, 928,
            512, 512, 1023, 48, 465, 558, 843, 755,
        ];
        if left_align {
            for value in expected.iter_mut() {
                *value <<= 6;
            }
        }

        assert_eq!(expected.as_slice(), words_of(&frame).as_slice());
    }
}

#[test]
fn prepacked_444_uses_the_selected_matrix_and_nominal_range() {
    // The third row: this BT.2020 Cr rounds down when the complement is computed in single precision.
    for (matrix, full, red, y, cb, cr) in
        [(1, false, 65535_u16, 250_u16, 409_u16, 960_u16), (9, false, 65535, 294, 387, 960), (9, true, 32511, 133, 441, 765)]
    {
        const MAX: u16 = u16::MAX;
        let planes: [u16; 9] = [0, MAX, 0, 0, MAX, 0, 0, MAX, red];
        let mut frame = bytes_of(&planes);

        yuv_code::from_planar_rgb_to_444(&mut frame, 3, 1, matrix, full, &none(), false).unwrap();

        let expected: [u16; 9] = [if full { 0 } else { 64 }, if full { 1023 } else { 940 }, y, 512, 512, cb, 512, 512, cr];
        assert_eq!(expected.as_slice(), words_of(&frame).as_slice());
    }
}

#[test]
fn limited_420_uses_the_left_column_chroma_and_nominal_black_and_white() {
    const MAX: u16 = u16::MAX;
    // Two asymmetric 2x2 blocks. GBR planes top to bottom.
    let planes: [u16; 24] = [
        0, MAX, 0, 0, MAX, 0, 0, MAX,
        0, MAX, MAX, 0, 0, 0, 0, MAX,
        MAX, MAX, 0, 0, 0, 0, MAX, MAX,
    ];
    let rgb = bytes_of(&planes);
    let mut yuv = vec![0_u8; 12];
    yuv_code::from_planar_rgb_to_limited_420(&rgb, &mut yuv, 4, 2, &none(), false).unwrap();

    let expected: [u8; 12] = [63, 235, 32, 16, 173, 16, 63, 235, 72, 171, 133, 179];
    assert_eq!(expected.as_slice(), yuv.as_slice());
}

#[test]
fn half_height_limited_420_averages_chroma_from_the_retained_rows() {
    const MAX: u16 = u16::MAX;
    let planes: [u16; 24] = [
        0, 0, 0, 0, MAX, 0, 0, 0,
        0, 0, MAX, MAX, MAX, 0, MAX, MAX,
        MAX, 0, 0, 0, MAX, 0, 0, 0,
    ];
    let rgb = bytes_of(&planes);
    let mut packed = vec![0_u8; 6];
    yuv_code::from_planar_rgb_to_limited_420(&rgb, &mut packed, 2, 4, &none(), true).unwrap();

    let expected: [u8; 6] = [63, 16, 235, 16, 115, 184];
    assert_eq!(expected.as_slice(), packed.as_slice());
}

#[test]
fn packed_rgb24_limited_420_keeps_cpu_rounding_and_left_sited_chroma() {
    // The third pixel is at a luma rounding boundary for fused arithmetic.
    let rgb: [u8; 24] = [
        117, 60, 192, 246, 98, 84, 249, 203, 183, 14, 95, 146,
        162, 137, 186, 98, 150, 230, 189, 21, 88, 199, 51, 15,
    ];
    let mut yuv = vec![0_u8; 12];
    yuv_code::from_packed_rgb24_to_limited_420(&rgb, &mut yuv, 4, 2, &none(), false).unwrap();

    let expected: [u8; 12] = [86, 126, 198, 86, 141, 140, 69, 85, 164, 128, 142, 174];
    assert_eq!(expected.as_slice(), yuv.as_slice());
}

#[test]
fn packed_rgb24_full_420_keeps_full_luma_and_centered_left_sited_chroma() {
    let rows: [(i32, [u8; 18]); 2] = [
        (1, [18, 0, 54, 255, 82, 211, 18, 237, 54, 201, 146, 62, 255, 99, 168, 116, 255, 144]),
        (9, [15, 0, 67, 255, 83, 214, 15, 240, 67, 188, 146, 69, 255, 93, 167, 118, 255, 145]),
    ];
    for (matrix, expected) in rows {
        let rgb: [u8; 36] = [
            0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 255, 255, 117, 60, 192, 249, 203, 183,
            0, 0, 255, 255, 255, 0, 255, 0, 0, 0, 255, 255, 162, 137, 186, 189, 21, 88,
        ];
        let mut yuv = vec![0_u8; 18];
        yuv_code::from_packed_rgb24_to_full_420(&rgb, &mut yuv, 6, 2, &none(), matrix).unwrap();
        assert_eq!(expected.as_slice(), yuv.as_slice());
    }
}

#[test]
fn packed_rgb24_half_height_420_reduces_chroma_after_dropping_odd_rows() {
    let rgb: [u8; 24] = [
        255, 0, 0, 0, 0, 0,
        0, 0, 255, 0, 0, 255,
        255, 255, 255, 0, 0, 0,
        0, 255, 0, 0, 255, 0,
    ];
    let mut yuv = vec![0_u8; 6];
    yuv_code::from_packed_rgb24_to_limited_420(&rgb, &mut yuv, 2, 4, &none(), true).unwrap();

    let expected: [u8; 6] = [63, 16, 235, 16, 115, 184];
    assert_eq!(expected.as_slice(), yuv.as_slice());
}

#[test]
fn black_white_and_grey_have_no_colour() {
    assert_eq!((0, 512, 512), convert(0, 0, 0));
    assert_eq!((1023, 512, 512), convert(65535, 65535, 65535));
    for grey in (0..=65535_u16).step_by(257) {
        let (y, cb, cr) = convert(grey, grey, grey);
        assert_eq!(round_away(f64::from(grey) * 1023.0 / 65535.0), y);
        assert_eq!((512, 512), (cb, cr));
    }
}

#[test]
fn primaries_are_the_bt709_codes_and_stay_in_range() {
    // 1023 x 0.2126 = 217.49; Cb = 512 - 117.21; Cr = 512 + 511.5, which the 10-bit range cuts to 1023.
    assert_eq!((217, 395, 1023), convert(65535, 0, 0));
    assert_eq!((732, 118, 47), convert(0, 65535, 0));
    assert_eq!((74, 1023, 465), convert(0, 0, 65535));
}

#[test]
fn is_rounded_not_truncated() {
    // 48 of 65535 is 0.749 of a 10-bit step, 31 is 0.484: a truncating conversion gives 0 for both.
    assert_eq!(1, convert(48, 48, 48).0);
    assert_eq!(0, convert(31, 31, 31).0);

    // Over all greys the mean error of rounding is zero; truncation would lose half a code.
    let mut sum = 0.0;
    for grey in 0..=65535_u16 {
        sum += f64::from(convert(grey, grey, grey).0) - (f64::from(grey) * 1023.0 / 65535.0);
    }

    let mean = sum / 65536.0;
    assert!((-0.001..=0.001).contains(&mean), "{mean}");
}

#[test]
fn random_colours_are_within_half_a_code_of_the_definition() {
    let mut random = DotNetRandom::new(709);
    let mut worst: f64 = 0.0;
    for _ in 0..200_000 {
        let (red, green, blue) =
            (random.next_below(65536) as u16, random.next_below(65536) as u16, random.next_below(65536) as u16);
        let (y, cb, cr) = convert(red, green, blue);
        let (exact_y, exact_cb, exact_cr) = exact(red, green, blue);
        worst = worst.max((f64::from(y) - exact_y).abs());
        worst = worst.max((f64::from(cb) - exact_cb.clamp(0.0, 1023.0)).abs());
        worst = worst.max((f64::from(cr) - exact_cr.clamp(0.0, 1023.0)).abs());
    }

    // Half a code, plus what the 2^30 fixed point can move a tie by.
    assert!((0.0..=0.5001).contains(&worst), "{worst}");
}

#[test]
fn the_matrix_of_full_range_bt709_is_the_one_the_export_has_always_used() {
    // Pinned: an export that is full range with the BT.709 matrix must not move by a code.
    let pinned: [i64; 12] = [
        3563407, 11987530, 1210151, 536870912,
        -1920353, -6460191, 8380544, 550292684800,
        8380544, -7612097, -768447, 550292684800,
    ];
    assert_eq!(&pinned, yuv_code::bt709_full_range_10());
    assert_eq!(pinned, matrix(1, true));
    assert_eq!(pinned, yuv_code::get_matrix(1, true, true, false).unwrap());
    assert!(matches!(yuv_code::get_matrix(2, true, false, false), Err(Error::ArgumentOutOfRange { .. })));
}

#[test]
fn limited_range_has_black_at_64_white_at_940_and_neutral_grey() {
    for matrix_coefficients in [1, 9] {
        let matrix = matrix(matrix_coefficients, false);
        assert_eq!((64, 512, 512), convert_with(&matrix, 0, 0, 0));
        assert_eq!((940, 512, 512), convert_with(&matrix, 65535, 65535, 65535));
        for grey in (0..=65535).step_by(257) {
            let (y, cb, cr) = convert_with(&matrix, grey, grey, grey);
            assert_eq!(round_away(64.0 + (f64::from(grey) * 876.0 / 65535.0)), y);
            assert_eq!((512, 512), (cb, cr));
        }

        // The colour differences reach 64 and 960, never further.
        assert_eq!(960, convert_with(&matrix, 65535, 0, 0).2);
        assert_eq!(64, convert_with(&matrix, 0, 65535, 65535).2);
        assert_eq!(960, convert_with(&matrix, 0, 0, 65535).1);
        assert_eq!(64, convert_with(&matrix, 65535, 65535, 0).1);
    }
}

#[test]
fn primaries_are_the_codes_of_each_matrix_and_range() {
    // BT.709 limited: 64 + 876 x 0.2126 = 250.24; Cb = 512 - 896 x 0.2126 / 1.8556 = 409.34.
    assert_eq!((250, 409, 960), convert_with(&matrix(1, false), 65535, 0, 0));
    // BT.2020 full: 1023 x 0.2627 = 268.74; Cb = 512 - 1023 x 0.2627 / 1.8814 = 369.16; Cr = 512 + 511.5.
    assert_eq!((269, 369, 1023), convert_with(&matrix(9, true), 65535, 0, 0));
    // BT.2020 limited: 64 + 876 x 0.678 = 657.93; Cb = 512 - 896 x 0.678 / 1.8814 = 189.11; Cr = 512 - 896 x 0.678 / 1.4746 = 100.03.
    assert_eq!((658, 189, 100), convert_with(&matrix(9, false), 0, 65535, 0));
}

#[test]
fn random_colours_are_within_half_a_code_of_the_definition_for_each_matrix_and_range() {
    for (matrix_coefficients, full_range) in [(1, true), (1, false), (9, true), (9, false)] {
        let matrix = matrix(matrix_coefficients, full_range);
        let mut random = DotNetRandom::new(2020 + matrix_coefficients);
        let mut worst: f64 = 0.0;
        for _ in 0..200_000 {
            let (red, green, blue) = (random.next_below(65536), random.next_below(65536), random.next_below(65536));
            let (y, cb, cr) = convert_with(&matrix, red, green, blue);
            let (exact_y, exact_cb, exact_cr) = exact_for(matrix_coefficients, full_range, red, green, blue);
            worst = worst.max((f64::from(y) - exact_y).abs());
            worst = worst.max((f64::from(cb) - exact_cb.clamp(0.0, 1023.0)).abs());
            worst = worst.max((f64::from(cr) - exact_cr.clamp(0.0, 1023.0)).abs());
        }

        assert!((0.0..=0.5001).contains(&worst), "{worst}");
    }
}

fn ffmpeg_limited(matrix_coefficients: i32, red: i32, green: i32, blue: i32) -> (i32, i32, i32) {
    let c: [i64; 9] = if matrix_coefficients == 1 {
        [5983, 20127, 2032, -3298, -11094, 14392, 14392, -13073, -1320]
    } else {
        [7393, 19080, 1669, -4019, -10373, 14392, 14392, -13235, -1158]
    };
    let code = |row: usize, black: i64| -> i32 {
        let sixteen = (((c[3 * row] * i64::from(red))
            + (c[(3 * row) + 1] * i64::from(green))
            + (c[(3 * row) + 2] * i64::from(blue))
            + (black << 15)
            + (1 << 14))
            >> 15)
            .clamp(0, 65535);
        ((sixteen + 32).min(65535) >> 6) as i32
    };

    (code(0, 4096), code(1, 32768), code(2, 32768))
}

#[test]
fn ffmpeg_limited_levels_are_ffmpegs_steps_and_put_white_at_943() {
    for matrix_coefficients in [1, 9] {
        let matrix = yuv_code::get_matrix(matrix_coefficients, false, true, false).unwrap();
        assert_eq!((943, 512, 512), convert_with(&matrix, 65535, 65535, 65535));
        assert_eq!((64, 512, 512), convert_with(&matrix, 0, 0, 0));
        let mut random = DotNetRandom::new(943);
        for index in 0..300_000 {
            let (mut red, mut green, blue);
            if index < 65536 {
                red = index;
                green = index;
                blue = index;
            } else if index < 100_000 {
                // Saturated colours: the 16-bit clip takes part.
                red = random.next_below(2) * 65535;
                green = random.next_below(65536);
                blue = random.next_below(2) * 65535;
                if index % 3 == 0 {
                    std::mem::swap(&mut red, &mut green);
                }
            } else {
                red = random.next_below(65536);
                green = random.next_below(65536);
                blue = random.next_below(65536);
            }

            assert_eq!(ffmpeg_limited(matrix_coefficients, red, green, blue), convert_with(&matrix, red, green, blue));
        }
    }
}
