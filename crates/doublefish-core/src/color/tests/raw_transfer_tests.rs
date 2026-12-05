//! Port of tests/DoubleFish.Core.Tests/Color/RawTransferTests.cs.

use sha2::{Digest, Sha256};

use super::temporary_directory::TemporaryDirectory;
use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, r5c_output, sample, sha256_hex, words_as_bytes};
use crate::color::raw_profile_lut::{to_hex_string, RawProfileLut};
use crate::color::{raw_exposure, raw_transfer};
use crate::support::cmath;
use crate::support::test_support::assert_equal_precision;

// Reference digests were captured from the Canon 1.11 CPU builders. They
// cover every 16-bit code in all 37 dynamic-range tables, V1 then V2.
#[test]
fn direct_transfer_matches_the_complete_reference_tables() {
    for (gamma, expected) in [
        (RawGamma::CanonLog2, "EA02030765FAA84091D6FEF469F768CDD0A86879738757995FC113A15314E7F8"),
        (RawGamma::CanonLog3, "A7CF5DA285991BDF84FAF9E80CD5E65BC92978A0D0B215A2616BDE6492898464"),
        (RawGamma::Bt709, "505751079C98A75C81B9ABF53E4A5B666F8DE4CB402A2F5701B765D5F174E5DB"),
        (RawGamma::WideDr, "ED66CEDA805E4B136A2F152BF8D5A9EE06D234BDE53EC0A5CDDCD58D47656317"),
        (RawGamma::Dci, "239C423B8C2DACCAFFD81127E583FF7EA328DC0D90C84A6825CC777439C8318E"),
    ] {
        let mut hash = Sha256::new();
        for range in 0..=36 {
            let v1 = raw_transfer::create_cinema_gamut_table(range, gamma, false).unwrap();
            let v2 = raw_transfer::create_cinema_gamut_table(range, gamma, true).unwrap();
            hash.update(words_as_bytes(&v1));
            hash.update(words_as_bytes(&v2));
        }

        assert_eq!(expected, to_hex_string(&hash.finalize()), "{gamma:?}");
    }
}

#[test]
fn sharpening_reads_the_shadow_clipping_range_before_video_expansion() {
    for (gamma, minimum, middle, maximum) in
        [(RawGamma::WideDr, 124, 39, 16), (RawGamma::CanonLog2, 130, 41, 17), (RawGamma::CanonLog3, 512, 205, 82)]
    {
        assert_eq!(minimum, raw_transfer::get_shadow_clipping_range(0, gamma));
        assert_eq!(middle, raw_transfer::get_shadow_clipping_range(20, gamma));
        assert_eq!(maximum, raw_transfer::get_shadow_clipping_range(36, gamma));
    }
}

#[test]
fn hdr_pretransform_matches_the_complete_reference_table() {
    for (gamma, expected) in [
        (RawGamma::Pq, "BA6623599AB6E6FF5A0F06F32A8F239665A3ADC5163A4278FC99F1B3152A0271"),
        (RawGamma::Hlg, "D7C76FC39CB0FB2118DF330DDD189723BC2A2917E5D7F75711A73FCD6ABFF6A0"),
    ] {
        let table = raw_transfer::get_hdr_pre_table(gamma);
        assert_eq!(expected, sha256_hex(&words_as_bytes(table)));
    }
}

#[test]
fn r5c_hdr_cube_uses_the_video_lattice_and_expands_after_interpolation() {
    let _state = test_state::shared();
    for gamma in [RawGamma::Pq, RawGamma::Hlg] {
        let pre = raw_transfer::get_hdr_pre_table(gamma);
        let look = r5c_output(RawColorSpace::Bt2020, gamma);
        assert!(std::ptr::eq(pre, look.worker_tables().2.unwrap()));
        assert!(look.worker_tables().1);
        let mut previous = -1_i32;
        for code in (0..=usize::from(u16::MAX)).step_by(257) {
            let result = sample(&look, code as u16, code as u16, code as u16);
            assert_eq!(result[0], result[1]);
            assert_eq!(result[0], result[2]);
            assert!(i32::from(result[0]) >= previous);
            // The upper eleven input bits address a 32-code lattice.
            let expected = RawProfileLut::expand_video_range(i32::from(pre[code]) & !31);
            assert_distance(result[0], i32::from(expected), 2);
            previous = i32::from(result[0]);
        }
    }
}

#[test]
fn local_r5c_hdr_cube_keeps_the_pre_transfer_and_range_expansion() {
    let _state = test_state::shared();
    for gamma in [RawGamma::Pq, RawGamma::Hlg] {
        let directory = TemporaryDirectory::new();
        let path = directory.file_text("output.bin");
        let bytes = vec![0_u8; RawProfileLut::NODE_WORDS * size_of::<u16>()];
        std::fs::write(&path, &bytes).unwrap();

        let hash = sha256_hex(&bytes);
        let table = RawProfileLut::read_local_r5c_table(&path, &hash, true, Some(gamma)).expect("the file verifies");
        assert!(table.uses_installed_data());
        assert!(!r5c_output(RawColorSpace::Bt2020, gamma).uses_installed_data());
        assert!(std::ptr::eq(raw_transfer::get_hdr_pre_table(gamma), table.worker_tables().2.unwrap()));
        assert!(table.worker_tables().1);
    }
}

#[test]
fn r5c_exposure_uses_the_iso_lattice_and_keeps_extreme_residuals() {
    for (recorded_iso, custom_iso, brightness, expected_range, expected_residual) in [
        (800, Some(400), 0.0_f32, 24, 0.0_f32),
        (800, Some(1600), 0.0, 36, 1.0),
        (800, None, -1.0, 24, 0.0),
        (800, None, 1.0, 36, 1.0),
        (1600, Some(1600), 0.0, 36, 0.0),
        (800, Some(102400), 3.0, 36, 10.0),
    ] {
        let result = raw_exposure::resolve_r5c(recorded_iso, custom_iso, 36, 800, brightness).unwrap();
        assert_eq!((expected_range, expected_residual), result);
    }
}

#[test]
fn exposures_above_two_stops_advance_at_the_verified_boundary() {
    let result =
        raw_exposure::split_range(24, 2.001, raw_exposure::BRIGHTNESS_RANGE_STEPS_ABOVE_TWO_STOPS).unwrap();
    assert_eq!(25, result.0);
    assert!((1.91766_f32..=1.91767_f32).contains(&result.1), "{}", result.1);
}

#[test]
fn linear_exposure_keeps_the_verified_recorded_gain_above_the_last_table() {
    let high = raw_exposure::resolve_linear(6400, None, 36, 0.0, Some(20478)).unwrap();
    assert_eq!(36, high.0);
    assert_equal_precision(f64::from(20478.0_f32 / 16000.0_f32), f64::from(cmath::pow_f32(2.0, high.1)), 6);
    assert_eq!((4, 0.0_f32), raw_exposure::resolve_linear(100, None, 4, 0.0, Some(2559)).unwrap());
    assert_eq!((36, 0.0_f32), raw_exposure::resolve_linear(6400, None, 36, 0.0, None).unwrap());
}

#[test]
fn linear_exposure_advances_the_transfer_for_large_iso_changes() {
    for (selected_iso, brightness, expected_range, expected_residual) in [
        (800, 0.0_f32, 16, 2.0_f32),
        (1250, 0.0, 24, 2.0),
        (1600, 0.0, 28, 2.0),
        (3200, 0.0, 36, 7.0 / 3.0),
        (12800, 0.0, 36, 13.0 / 3.0),
        (12800, 1.0, 36, 16.0 / 3.0),
    ] {
        let result = raw_exposure::resolve_linear(100, Some(selected_iso), 4, brightness, None).unwrap();

        assert_eq!(expected_range, result.0);
        assert_equal_precision(f64::from(expected_residual), f64::from(result.1), 5);
    }
}

#[test]
fn calibrated_linear_exposure_moves_iso_through_the_transfer_before_applying_brightness() {
    for (recorded_iso, selected_iso, range_index, brightness, expected_range, expected_residual) in [
        (12800, 3200, 36, 0.7_f32, 12, 0.7_f32),
        (100, 400, 4, 0.0, 28, 0.0),
        (100, 800, 4, 0.0, 36, 1.0 / 3.0),
        (100, 1250, 4, 0.0, 36, 1.0),
        (100, 6400, 4, -1.1, 36, 2.233333),
        (100, 102400, 4, 0.0, 36, 7.3333335),
        (6400, 1600, 36, -0.7, 4, -0.0333333),
    ] {
        let result =
            raw_exposure::resolve_calibrated_linear(recorded_iso, Some(selected_iso), range_index, brightness).unwrap();

        assert_eq!((expected_range, expected_residual), result, "{recorded_iso} {selected_iso}");
    }
}