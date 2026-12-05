//! Port of tests/DoubleFish.Core.Tests/Color/R5CAvcVerticalFilterTests.cs.

use crate::color::r5c_avc_vertical_filter;
use crate::CancellationToken;

/// The generator behind `new System.Random(seed)` (.NET's seeded compatibility algorithm, a
/// subtractive generator after Knuth), so that the ported tests see the same pseudo-random data
/// as the C# tests. No C# file corresponds to it.
pub(super) struct DotnetRandom {
    seed_array: [i32; 56],
    inext: usize,
    inextp: usize,
}

impl DotnetRandom {
    pub(super) fn new(seed: i32) -> DotnetRandom {
        let mut seed_array = [0_i32; 56];
        let subtraction = if seed == i32::MIN { i32::MAX } else { seed.abs() };
        let mut mj = 161_803_398 - subtraction;
        seed_array[55] = mj;
        let mut mk = 1_i32;
        let mut ii = 0_usize;
        for _ in 1..55 {
            ii += 21;
            if ii >= 55 {
                ii -= 55;
            }
            seed_array[ii] = mk;
            mk = mj.wrapping_sub(mk);
            if mk < 0 {
                mk = mk.wrapping_add(i32::MAX);
            }
            mj = seed_array[ii];
        }
        for _ in 1..5 {
            for i in 1..56 {
                let mut n = i + 30;
                if n >= 55 {
                    n -= 55;
                }
                seed_array[i] = seed_array[i].wrapping_sub(seed_array[1 + n]);
                if seed_array[i] < 0 {
                    seed_array[i] = seed_array[i].wrapping_add(i32::MAX);
                }
            }
        }
        DotnetRandom { seed_array, inext: 0, inextp: 21 }
    }

    fn internal_sample(&mut self) -> i32 {
        let mut inext = self.inext + 1;
        if inext >= 56 {
            inext = 1;
        }
        let mut inextp = self.inextp + 1;
        if inextp >= 56 {
            inextp = 1;
        }
        let mut value = self.seed_array[inext].wrapping_sub(self.seed_array[inextp]);
        if value == i32::MAX {
            value -= 1;
        }
        if value < 0 {
            value = value.wrapping_add(i32::MAX);
        }
        self.seed_array[inext] = value;
        self.inext = inext;
        self.inextp = inextp;
        value
    }

    /// `Random.Next(maxValue)`.
    pub(super) fn next(&mut self, max_value: i32) -> i32 {
        (f64::from(self.internal_sample()) * (1.0 / f64::from(i32::MAX)) * f64::from(max_value)) as i32
    }

    /// `Random.NextBytes(buffer)`.
    pub(super) fn next_bytes(&mut self, buffer: &mut [u8]) {
        for byte in buffer {
            *byte = self.internal_sample() as u8;
        }
    }
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

/// Not in the C#: the generator above gives what `System.Random` gave the C# tests.
#[test]
fn dotnet_random_matches_system_random() {
    use crate::color::r5c_avc_vertical_filter::oracle_support::{folder, read, read_i32};
    let Some(folder) = folder("dotnet_random_matches_system_random") else {
        return;
    };
    let mut bytes = [0_u8; 64];
    DotnetRandom::new(4412).next_bytes(&mut bytes);
    assert_eq!(read(&folder, "random_bytes_4412"), bytes);
    let mut random = DotnetRandom::new(8831);
    let values: Vec<i32> = (0..64).map(|index| random.next(1 << (10 + index % 3))).collect();
    assert_eq!(read_i32(&folder, "random_next_8831"), values);
}

#[test]
fn filters_each_420_plane_with_replicated_rows_and_its_nominal_limits() {
    let source: [u8; 12] = [0, 255, 80, 220, 201, 255, 255, 16, 0, 255, 254, 255];
    let mut output = [0_u8; 12];

    r5c_avc_vertical_filter::filter_limited_420(&source, &mut output, 2, 4, &CancellationToken::none()).unwrap();

    let expected: [u8; 12] = [20, 235, 90, 235, 184, 187, 235, 76, 64, 191, 240, 240];
    assert_eq!(expected, output);
}

#[test]
fn clips_the_tracking_taps_before_summing_at_ten_bit_precision() {
    for (above, center, below, expected) in [(0, 200, 255, 651), (186, 201, 240, 823), (16, 17, 16, 66), (255, 255, 255, 940)]
    {
        assert_eq!(expected, r5c_avc_vertical_filter::luma_code_10bit(above, center, below));
    }
}

#[test]
fn promotes_full_range_avc_taps_before_rounding_the_vertical_mean() {
    for (above, center, below, expected) in
        [(0, 0, 0, 0), (255, 255, 255, 1023), (0, 128, 255, 513), (43, 43, 43, 173), (212, 213, 212, 852)]
    {
        assert_eq!(expected, r5c_avc_vertical_filter::luma_code_10bit_full_range(above, center, below));
    }
}

#[test]
fn promotes_picture_luma_and_reconstructs_both_clamped_422_chroma_phases() {
    for full_range in [false, true] {
        let source: [u8; 24] = [
            20, 42, 0, 255, 90, 100, 194, 215, 24, 45, 60, 244, 134, 140, 235, 16, 0, 70, 233, 255, 255, 131, 23, 0,
        ];
        let mut output = [0_u8; 64];

        r5c_avc_vertical_filter::promote_picture_420_to_422(
            &source,
            &mut output,
            2,
            8,
            full_range,
            &CancellationToken::none(),
        )
        .unwrap();

        let expected: [u16; 32] = if full_range {
            [
                80, 168, 0, 1023, 361, 401, 778, 863, 96, 181, 241, 979, 538, 562, 943, 64, 0, 42, 178, 432, 803, 999,
                1020, 1023, 1023, 932, 657, 405, 175, 43, 9, 0,
            ]
        } else {
            [
                80, 168, 64, 940, 360, 400, 776, 860, 96, 180, 240, 940, 536, 560, 940, 64, 64, 93, 190, 427, 803, 960,
                960, 960, 960, 882, 643, 406, 172, 64, 64, 64,
            ]
        };
        assert_eq!(expected.to_vec(), words(&output), "full range {full_range}");
    }
}

#[test]
fn picture_rows_match_one_pair_at_a_time_across_vector_and_tail_columns() {
    for full_range in [false, true] {
        const WIDTH: usize = 38;
        const HEIGHT: usize = 8;
        const CHROMA_WIDTH: usize = WIDTH / 2;
        const LUMA_SIZE: usize = WIDTH * HEIGHT;
        let mut input = vec![0_u8; LUMA_SIZE * 3 / 2];
        DotnetRandom::new(4412).next_bytes(&mut input);
        let mut output = vec![0_u8; LUMA_SIZE * 4];
        let none = CancellationToken::none();
        r5c_avc_vertical_filter::promote_picture_420_to_422(
            &input,
            &mut output,
            WIDTH as i32,
            HEIGHT as i32,
            full_range,
            &none,
        )
        .unwrap();
        let whole = words(&output);

        let mut pair = vec![0_u8; HEIGHT * 3];
        let mut decoded_pair = vec![0_u8; HEIGHT * 8];
        for column in 0..CHROMA_WIDTH {
            for row in 0..HEIGHT {
                pair[2 * row..2 * row + 2].copy_from_slice(&input[row * WIDTH + 2 * column..row * WIDTH + 2 * column + 2]);
            }
            for row in 0..HEIGHT / 2 {
                pair[2 * HEIGHT + row] = input[LUMA_SIZE + row * CHROMA_WIDTH + column];
                pair[5 * HEIGHT / 2 + row] = input[5 * LUMA_SIZE / 4 + row * CHROMA_WIDTH + column];
            }

            r5c_avc_vertical_filter::promote_picture_420_to_422(
                &pair,
                &mut decoded_pair,
                2,
                HEIGHT as i32,
                full_range,
                &none,
            )
            .unwrap();
            let decoded = words(&decoded_pair);
            for row in 0..HEIGHT {
                assert_eq!(decoded[2 * row], whole[row * WIDTH + 2 * column]);
                assert_eq!(decoded[2 * row + 1], whole[row * WIDTH + 2 * column + 1]);
                assert_eq!(decoded[2 * HEIGHT + row], whole[LUMA_SIZE + row * CHROMA_WIDTH + column]);
                assert_eq!(decoded[3 * HEIGHT + row], whole[3 * LUMA_SIZE / 2 + row * CHROMA_WIDTH + column]);
            }
        }
    }
}
