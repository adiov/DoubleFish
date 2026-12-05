//! Port of tests/DoubleFish.Core.Tests/Color/WideDrProfileLutTests.cs.

use std::sync::Arc;

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, assert_distances, r5c_output, sample, sha256_hex, words_as_bytes};
use crate::color::raw_profile_lut::RawProfileLut;
use crate::color::raw_transfer;

fn to_studio_range(value: f64) -> u16 {
    crate::color::numeric::to_u16((value * 56064.0 + 4096.0).round_ties_even())
}

#[test]
fn mark_ii_accuracy_gamut_reproduces_the_generated_analysis_cube() {
    let analysis = RawProfileLut::for_r5_mark_ii_accuracy();
    assert!(!Arc::ptr_eq(&RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap(), &analysis));
    let hash = sha256_hex(&words_as_bytes(analysis.worker_tables().0));
    assert_eq!("B02C39ECF6C6CA251A2D963D54FE3DF2502D236049C8C201FC13D278CDD9E435", hash);
}

#[test]
fn samples_rgb_in_red_fastest_order_and_expands_studio_range() {
    const SIZE: usize = 33;
    let mut nodes = vec![0_u16; SIZE * SIZE * SIZE * 3];
    let mut entry = 0;
    for blue in 0..SIZE {
        for green in 0..SIZE {
            for red in 0..SIZE {
                nodes[entry] = to_studio_range(red as f64 / (SIZE as f64 - 1.0));
                nodes[entry + 1] = to_studio_range(green as f64 / (SIZE as f64 - 1.0));
                nodes[entry + 2] = to_studio_range(blue as f64 / (SIZE as f64 - 1.0));
                entry += 3;
            }
        }
    }

    let actual = RawProfileLut::new(nodes, true, None);
    let sampled = sample(&actual, 8192, 31129, 65535);
    assert!((8190..=8193).contains(&sampled[0]), "{}", sampled[0]);
    assert!((31102..=31105).contains(&sampled[1]), "{}", sampled[1]);
    assert!((65501..=65504).contains(&sampled[2]), "{}", sampled[2]);
}

#[test]
fn generated_looks_preserve_neutral_grey() {
    for (gamma, expected) in [
        (RawGamma::Bt709, 0.4337),
        (RawGamma::WideDr, 0.41),
        (RawGamma::Cmt709, 0.399),
        (RawGamma::Canon709, 0.436),
        (RawGamma::Pq, 0.38),
        (RawGamma::Hlg, 0.378),
    ] {
        let space = if matches!(gamma, RawGamma::Pq | RawGamma::Hlg) { RawColorSpace::Bt2020 } else { RawColorSpace::Bt709 };
        let look = RawProfileLut::for_output(space, gamma).unwrap();
        let input = raw_transfer::encode_scene(0.2, RawGamma::CanonLog2, false, false);
        let output = sample(&look, input, input, input);

        assert_eq!(output[0], output[1]);
        assert_eq!(output[1], output[2]);
        let level = f64::from(output[0]) / f64::from(u16::MAX);
        assert!(level >= expected - 0.025 && level <= expected + 0.025, "{gamma:?}: {level}");
    }
}

#[test]
fn generated_log2_uses_the_full_normalized_cube_domain() {
    for (input, expected) in [(18432_u16, 18432_u16), (36864, 36863), (57344, 57343)] {
        let look = RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
        let output = sample(&look, input, input, input);

        assert_eq!(expected, output[0]);
        assert_eq!(expected, output[1]);
        assert_eq!(expected, output[2]);
    }
}

#[test]
fn wide_dr_preserves_an_out_of_gamut_green_primary() {
    let look = RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::WideDr).unwrap();
    let output = sample(&look, 0, 36000, 0);

    assert!(output[1] > 47000);
    assert!(output[0] < output[1] / 4);
    assert!(output[2] < output[1] / 4);
}

#[test]
fn r5c_wide_dr_expands_video_levels_after_interpolation() {
    let _state = test_state::shared();
    for space in [RawColorSpace::Bt709, RawColorSpace::Bt2020] {
        let standard = RawProfileLut::for_output(space, RawGamma::WideDr).unwrap();
        let fitted = r5c_output(space, RawGamma::WideDr);
        assert!(!Arc::ptr_eq(&standard, &fitted));
        assert!(fitted.worker_tables().1);
        assert!(!standard.worker_tables().1);
        let mut previous = 0_u16;

        for code in (0..=i32::from(u16::MAX)).step_by(31) {
            let grey = code as u16;
            let actual = sample(&fitted, grey, grey, grey);
            assert_eq!(actual[0], actual[1]);
            assert_eq!(actual[0], actual[2]);
            assert!(actual[0] >= previous);
            previous = actual[0];

            if code >= 6144 {
                let expected = sample(&standard, grey, grey, grey);
                // The R5 C neutral axis is the maker's own Wide DR curve, which the table follows within 7
                // codes; the landmark curve of the standard profile flattens toward 100 % and is up to about 400 codes below it just under the clip.
                assert_distance(actual[0], i32::from(expected[0]), 420);
            }
        }

        let actual = sample(&fitted, 6080, 6080, 6080);
        assert_eq!(0, actual[0]);
    }
}

#[test]
fn r5c_wide_dr_approximates_held_signed_shadows() {
    let _state = test_state::shared();
    for (space, red, green, blue, measured_red, measured_green, measured_blue, tolerance) in [
        (RawColorSpace::Bt709, 6080_u16, 4111_u16, 5359_u16, 8, 0, 0, 8),
        (RawColorSpace::Bt2020, 9104, 6329, 4111, 2270, 64, 22, 100),
    ] {
        let output = sample(&r5c_output(space, RawGamma::WideDr), red, green, blue);

        assert_distances(output, [measured_red, measured_green, measured_blue], tolerance);
    }
}

#[test]
fn r5c_wide_dr_approximates_held_colour_samples() {
    let _state = test_state::shared();
    for (space, red, green, blue, measured_red, measured_green, measured_blue) in [
        (RawColorSpace::Bt709, 27867_u16, 24232_u16, 20220_u16, 39698, 23946, 11134),
        (RawColorSpace::Bt2020, 39205, 35647, 31148, 59467, 51041, 37747),
    ] {
        let output = sample(&r5c_output(space, RawGamma::WideDr), red, green, blue);

        assert_distances(output, [measured_red, measured_green, measured_blue], 200);
    }
}