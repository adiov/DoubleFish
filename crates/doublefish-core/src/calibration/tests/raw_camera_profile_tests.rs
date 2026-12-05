//! Port of tests/DoubleFish.Core.Tests/Calibration/RawCameraProfileTests.cs.
//!
//! The assertions on `RawCalibrationTables`, `get_bayer_white_balance`, `white_balance_tint` and
//! `HqColorRecipe` need the `color` feature (see `raw_calibration_tables.rs` and `raw_camera_profile.rs`).

#[cfg(feature = "color")]
use crate::api::RawGamma;
#[cfg(feature = "color")]
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_camera_profile::RawCameraProfile;
#[cfg(feature = "color")]
use crate::calibration::raw_frame_metadata::RawWhiteBalanceMetadata;
#[cfg(feature = "color")]
use crate::color::hq_color_recipe::HqColorRecipe;
#[cfg(feature = "color")]
use crate::color::raw_color_development::RawWhiteBalanceGains;
#[cfg(feature = "color")]
use crate::color::raw_white_balance;
use crate::support::test_support::assert_equal_precision;

fn read_linear_profile(model: u32) -> RawCameraProfile {
    let mut data: [u8; 26] = [73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    data[18..22].copy_from_slice(&model.to_le_bytes());
    RawCameraProfile::from_maker_note(&data).expect("a camera profile")
}

#[test]
fn recognizes_linear_sensors_without_an_r5c_body_trim() {
    for (model, round_to_nominal, adjusts_recorded_gains) in
        [(0x8000_0496_u32, false, false), (0x8000_0421, true, false), (0x8000_0517, false, true), (0x8000_0518, false, false)]
    {
        let profile = read_linear_profile(model);
        assert_eq!(14, profile.bit_depth);
        assert_eq!(round_to_nominal, profile.round_to_nominal_bayer);
        assert_eq!(adjusts_recorded_gains, profile.preserve_recorded_range_overflow);
        assert_eq!(matches!(model, 0x8000_0517 | 0x8000_0518), profile.supports_calibrated_hq_exposure_adjustments);
        #[cfg(feature = "color")]
        let (shooting_white, requested_white) =
            (RawWhiteBalanceGains::new(1.25, 1.0, 2.0), RawWhiteBalanceGains::new(2.0, 1.0, 1.75));
        #[cfg(feature = "color")]
        {
            assert_eq!(
                if adjusts_recorded_gains { RawWhiteBalanceGains::new(1.0, 1.0, 1.0) } else { shooting_white },
                profile.get_bayer_white_balance(shooting_white, shooting_white, false, None)
            );
            assert_eq!(
                if adjusts_recorded_gains { RawWhiteBalanceGains::new(1.6, 1.0, 0.875) } else { requested_white },
                profile.get_bayer_white_balance(requested_white, shooting_white, false, None)
            );
        }
        if model != 0x8000_0496 {
            assert!(std::ptr::eq(&profile.camera_to_cinema_gamut, profile.get_high_quality_camera_matrix(false)));
            #[cfg(feature = "color")]
            assert_eq!(
                profile.get_bayer_white_balance(requested_white, shooting_white, false, None),
                profile.get_bayer_white_balance(requested_white, shooting_white, true, Some(20478))
            );
        }

        #[cfg(feature = "color")]
        {
            assert!(RawCalibrationTables::for_camera(Some(&profile), 12, false).is_none());
            let tables = RawCalibrationTables::for_camera(Some(&profile), 14, false).expect("tables");
            assert_eq!(16384, tables.forward().len());
            assert_eq!(512, tables.forward()[1024]);
            assert_eq!(4608, tables.forward()[5120]);
            assert_eq!(5120, tables.inverse()[4608]);
            assert_eq!(8704, tables.get_hq_bayer_linear(2048).unwrap()[5120]);
            assert_eq!(if round_to_nominal { 4608 } else { 4609 }, tables.forward()[5121]);
            let refined_working = profile.has_calibrated_hq_bayer() && !round_to_nominal;
            assert_eq!(if refined_working { 5238 } else { 5237 }, tables.hq_linear_to_working()[833]);
            assert_eq!(if refined_working { 12567 } else { 12568 }, tables.hq_linear_to_working()[4948]);
            assert_eq!(if refined_working { 836 } else { 837 }, tables.hq_working_to_linear()[5265]);
            assert_eq!(if refined_working { 4675 } else { 4674 }, tables.hq_working_to_linear()[12382]);
        }
    }
}

#[test]
fn original_r5_keeps_nominal_sensor_rounding_with_either_working_curve() {
    let profile = read_linear_profile(0x8000_0421);
    assert!(profile.has_calibrated_hq_bayer());

    #[cfg(feature = "color")]
    {
        let fallback = RawCalibrationTables::for_camera(Some(&profile), 14, false).expect("tables");
        let calibrated = RawCalibrationTables::for_camera(Some(&profile), 14, true).expect("tables");

        assert_eq!(fallback.forward(), calibrated.forward());
        assert_eq!(fallback.inverse(), calibrated.inverse());
        assert_eq!(4608, calibrated.forward()[5121]);
        assert_eq!(4612, calibrated.forward()[5122]);
        assert_eq!(5237, fallback.hq_linear_to_working()[833]);
        assert_eq!(5238, calibrated.hq_linear_to_working()[833]);
        assert_eq!(836, calibrated.hq_working_to_linear()[5265]);
        let recipe = HqColorRecipe::new(&profile, calibrated, 28, 0.0, RawGamma::CanonLog2, true, None).unwrap();
        assert_eq!(1.071635008_f32, recipe.camera_matrix()[0]);
        assert!(recipe.requires_fused_cuda_matrix());
    }
}

#[test]
fn r6_profiles_use_their_measured_matrices_only_with_calibrated_bayer() {
    for (model, first, last) in [(0x8000_0517_u32, 1856, 1996), (0x8000_0518, 1832, 2032)] {
        let profile = read_linear_profile(model);
        assert!(profile.has_calibrated_hq_bayer());
        assert!(profile.add_hq_cpu_black_before_truncation);

        // Without the `color` feature there are no tables and no recipe, and `first` and `last` are unused.
        #[cfg(not(feature = "color"))]
        let _ = (first, last);
        #[cfg(feature = "color")]
        {
            let calibration = RawCalibrationTables::for_camera(Some(&profile), 14, false).expect("tables");
            let fallback = HqColorRecipe::new(&profile, calibration, 36, 0.0, RawGamma::CanonLog2, false, None).unwrap();
            let normalized = HqColorRecipe::new(&profile, calibration, 36, 0.0, RawGamma::CanonLog2, true, None).unwrap();

            assert_eq!(profile.camera_to_cinema_gamut[0] as f32, fallback.camera_matrix()[0]);
            assert!(!fallback.requires_fused_cuda_matrix());
            assert_eq!(first as f32 / 2048.0_f32, normalized.camera_matrix()[0]);
            assert_eq!(-150.0_f32 / 2048.0_f32, normalized.camera_matrix()[1]);
            assert_eq!(last as f32 / 2048.0_f32, normalized.camera_matrix()[8]);
            assert!(normalized.requires_fused_cuda_matrix());
        }
    }
}

#[test]
fn r5_mark_ii_applies_recorded_range_and_relative_white_balance_before_hq_interpolation() {
    for (range, expected) in [(8000, 1.4282), (15116, 1.4282), (16000, 1.4282), (20478, 1.8279)] {
        let profile = read_linear_profile(0x8000_0496);
        // Without the `color` feature there are no gains and no tables, and the row is unused.
        #[cfg(not(feature = "color"))]
        let _: (i32, f64) = (range, expected);
        #[cfg(feature = "color")]
        let manual = {
            let as_shot = RawWhiteBalanceGains::new(2162.0 / 1024.0, 1.0, 1353.0 / 1024.0);
            let unity = RawWhiteBalanceGains::new(1.0, 1.0, 1.0);
            let shooting = profile.get_bayer_white_balance(as_shot, as_shot, true, Some(range));
            let manual = profile.get_bayer_white_balance(unity, as_shot, true, Some(range));

            assert_equal_precision(expected, shooting.red, 4);
            assert_equal_precision(shooting.red, shooting.green, 10);
            assert_equal_precision(shooting.red, shooting.blue, 10);
            assert_equal_precision(shooting.red / as_shot.red, manual.red, 10);
            assert_equal_precision(shooting.blue / as_shot.blue, manual.blue, 10);
            assert_eq!(unity, profile.get_bayer_white_balance(unity, as_shot, false, Some(range)));
            manual
        };

        let matrix = profile.high_quality_camera_to_cinema_gamut.expect("a high-quality matrix");
        assert_eq!(1999.0 / 2048.0, matrix[0]);
        assert_eq!(62.0 / 2048.0, matrix[5]);
        assert!((0.999..=1.001).contains(&(matrix[0] + matrix[1] + matrix[2])));
        assert!((0.999..=1.001).contains(&(matrix[3] + matrix[4] + matrix[5])));
        assert!((0.999..=1.001).contains(&(matrix[6] + matrix[7] + matrix[8])));

        #[cfg(feature = "color")]
        {
            let tables = RawCalibrationTables::for_camera(Some(&profile), 14, false).expect("tables");
            let red_gain = (manual.red * 1024.0).round_ties_even() as i32;
            let green_gain = (manual.green * 1024.0).round_ties_even() as i32;
            assert!((6000..=9000).contains(&tables.get_hq_bayer_linear(red_gain).unwrap()[10000]));
            assert_eq!(range > 16000, tables.get_hq_bayer_linear(green_gain).unwrap()[10000] == 16383);
        }
    }
}

/// Compiled with the `color` feature only: `RawWhiteBalance` is in Color.
#[cfg(feature = "color")]
#[test]
fn r6_v_kelvin_and_tint_match_measured_gain_ratios() {
    for (kelvin, tint, red, blue) in
        [(3200, 0.0, 1.3516, 2.6386), (5200, 0.0, 1.8744, 1.7573), (3650, -3.1, 1.4449, 1.9761), (5700, 7.7, 2.3125, 2.1252)]
    {
        let profile = read_linear_profile(0x8000_0517);
        let white = RawWhiteBalanceMetadata {
            current_red: 1336,
            current_blue: 2738,
            baked_red: 1024,
            baked_blue: 1024,
            tungsten_red: 1336,
            tungsten_blue: 2738,
            daylight_red: 1913,
            daylight_blue: 1786,
        };
        let gains =
            raw_white_balance::from_linear_sensor_kelvin(&white, kelvin, tint, profile.white_balance_tint).expect("gains");

        assert!((0.98..=1.02).contains(&(gains.red / red)), "{kelvin} K, tint {tint}: red {}", gains.red);
        assert!((0.98..=1.02).contains(&(gains.blue / blue)), "{kelvin} K, tint {tint}: blue {}", gains.blue);
    }
}

#[test]
fn uses_the_first_matrix_in_the_c50_extended_trim() {
    const MATRIX_OFFSET: usize = 38;
    let mut data = vec![0_u8; MATRIX_OFFSET + 46 * size_of::<u16>()];
    let u16_to = |data: &mut [u8], offset: usize, value: u16| data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    let u32_to = |data: &mut [u8], offset: usize, value: u32| data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    u16_to(&mut data, 0, 0x4949);
    u16_to(&mut data, 2, 42);
    u32_to(&mut data, 4, 8);
    u16_to(&mut data, 8, 2);
    u16_to(&mut data, 10, 0x0010);
    u16_to(&mut data, 12, 4);
    u32_to(&mut data, 14, 1);
    u32_to(&mut data, 18, 0x4000_0227);
    u16_to(&mut data, 22, 0x4034);
    u16_to(&mut data, 24, 3);
    u32_to(&mut data, 26, 46);
    u32_to(&mut data, 30, MATRIX_OFFSET as u32);

    for i in 0..3 {
        u16_to(&mut data, MATRIX_OFFSET + 8 * i, 2048);
    }
    data[MATRIX_OFFSET + 18..].fill(0x80);

    let profile = RawCameraProfile::from_maker_note(&data).expect("a camera profile");
    assert_eq!(12, profile.bit_depth);
    assert_eq!(f64::from(0.970556_f32), profile.camera_to_cinema_gamut[0]);
    assert_eq!(f64::from(0.953939_f32), profile.camera_to_cinema_gamut[4]);
    assert_eq!(f64::from(0.954662_f32), profile.camera_to_cinema_gamut[8]);
    assert!(!profile.has_calibrated_hq_bayer());
    assert!(profile.has_calibrated_hq_companded_response());
    let measured_matrix = profile.get_high_quality_camera_matrix(true);
    assert_eq!(1987.0 / 2048.0, measured_matrix[0]);
    assert_eq!(1953.0 / 2048.0, measured_matrix[4]);
    assert_eq!(1960.0 / 2048.0, measured_matrix[8]);

    #[cfg(feature = "color")]
    {
        let fallback = RawCalibrationTables::for_camera(Some(&profile), 12, false).expect("tables");
        let measured = RawCalibrationTables::for_camera(Some(&profile), 12, true).expect("tables");
        assert!(!std::ptr::eq(fallback, measured));
        assert_eq!(512, measured.forward()[256]);
        assert_eq!(16383, measured.forward()[4076]);
        assert_eq!(702, fallback.forward()[1000]);
        assert_eq!(703, measured.forward()[1000]);
        assert_eq!(876, measured.forward()[1400]);
        assert_eq!(836, measured.hq_working_to_linear()[5265]);
        assert_eq!(measured.inverse(), fallback.inverse());
    }
}

#[test]
fn reads_signed_body_calibration_and_multiplies_in_model_order() {
    for little_endian in [true, false] {
        let mut data = vec![0_u8; 66];
        let u16_to = |data: &mut [u8], offset: usize, value: u16| {
            data[offset..offset + 2].copy_from_slice(&if little_endian { value.to_le_bytes() } else { value.to_be_bytes() });
        };
        let u32_to = |data: &mut [u8], offset: usize, value: u32| {
            data[offset..offset + 4].copy_from_slice(&if little_endian { value.to_le_bytes() } else { value.to_be_bytes() });
        };
        data[0] = if little_endian { b'I' } else { b'M' };
        data[1] = data[0];
        u16_to(&mut data, 2, 42);
        u32_to(&mut data, 4, 8);
        u16_to(&mut data, 8, 2);
        u16_to(&mut data, 10, 0x0010);
        u16_to(&mut data, 12, 4);
        u32_to(&mut data, 14, 1);
        u32_to(&mut data, 18, 0x4000_0218);
        u16_to(&mut data, 22, 0x4034);
        u16_to(&mut data, 24, 3);
        u32_to(&mut data, 26, 14);
        u32_to(&mut data, 30, 38);
        let body_trim: [i16; 9] = [2048, -128, 64, 0, 2048, 0, 0, 0, 2048];
        for (index, value) in body_trim.iter().enumerate() {
            u16_to(&mut data, 38 + index * size_of::<i16>(), *value as u16);
        }

        let profile = RawCameraProfile::from_maker_note(&data).expect("a camera profile");

        let matrix = profile.camera_to_cinema_gamut;
        assert_eq!(9, matrix.len());
        assert_eq!(f64::from(0.986328_f32), matrix[0]);
        assert_equal_precision(-0.2193555, matrix[1], 7);
        assert_equal_precision(0.20220975, matrix[2], 7);
        assert_eq!(f64::from(0.038086_f32), matrix[3]);

        #[cfg(feature = "color")]
        let tables = {
            let tables = RawCalibrationTables::for_camera(Some(&profile), 12, false).expect("tables");
            assert!(RawCalibrationTables::for_camera(Some(&profile), 10, false).is_none());
            assert_eq!(512, tables.forward()[256]);
            assert_eq!(16383, tables.forward()[4076]);
            assert_eq!(1024, tables.inverse()[512]);
            assert_eq!(2670, tables.hq_bayer_working()[256]);
            assert_eq!(512, tables.hq_working_to_linear()[2670]);
            assert_eq!(5237, tables.hq_linear_to_working()[833]);
            assert_eq!(12568, tables.hq_linear_to_working()[4948]);
            assert_eq!(837, tables.hq_working_to_linear()[5265]);
            assert_eq!(4674, tables.hq_working_to_linear()[12382]);
            assert_eq!(5237, tables.inverse()[833]);
            assert_eq!(12568, tables.inverse()[4948]);
            assert!(tables.forward().windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(std::ptr::eq(tables, RawCalibrationTables::for_camera(Some(&profile), 12, true).expect("tables")));
            assert!(!tables.uses_r5c_detail_calibration());
            let detail = RawCalibrationTables::for_r5c_detail();
            assert!(detail.uses_r5c_detail_calibration());
            assert_eq!(703, detail.forward()[1000]);
            assert_eq!(836, detail.hq_working_to_linear()[5265]);
            assert_eq!(4, detail.hq_sharpening_threshold()[0]);
            assert_eq!(27, detail.hq_sharpening_threshold()[64]);
            assert_eq!(133, detail.hq_sharpening_threshold()[1023]);
            assert_eq!(tables.inverse(), detail.inverse());
            tables
        };

        for model in [0x4000_0224_u32, 0x4000_0226] {
            u32_to(&mut data, 18, model);
            let other = RawCameraProfile::from_maker_note(&data).expect("a camera profile");
            assert!(!other.has_calibrated_hq_bayer());
            assert!(other.has_calibrated_hq_companded_response());
            #[cfg(feature = "color")]
            assert!(std::ptr::eq(tables, RawCalibrationTables::for_camera(Some(&other), 12, false).expect("tables")));
            assert_eq!(&matrix, other.get_high_quality_camera_matrix(true));
        }

        u32_to(&mut data, 18, 0x4000_0219);
        assert!(RawCameraProfile::from_maker_note(&data).is_none());
        u32_to(&mut data, 18, 0x4000_0218);
        assert!(RawCameraProfile::from_maker_note(&data[..data.len() - 1]).is_none());
    }
}
