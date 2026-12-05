//! Port of tests/DoubleFish.Core.Tests/Color/R5CGamutCompressionTests.cs.

use std::sync::LazyLock;

use crate::api::{RawColorSpace, RawGamma};
use crate::color::log_curves::{self, LogCurve};
use crate::color::matrix3x3::{Matrix3x3, Vector3};
use crate::color::numeric::to_u16;
use crate::color::r5c_gamut_compression::R5CGamutCompression;
use crate::color::raw_color_tables::{self, test_state};
use crate::color::raw_output_transform::RawOutputTransform;
use crate::color::raw_profile_lut::test_support::r5c_output;
use crate::color::raw_profile_lut::RawProfileLut;
use crate::color::rgb_color_space::RgbColorSpace;
use crate::support::dotnet_math;

static TO_BT709: LazyLock<Matrix3x3> =
    LazyLock::new(|| RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT709));
static WHITE: LazyLock<f64> = LazyLock::new(|| log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9);
// The C# defaults: no floor, no source white, the source top of Canon Log 2.
static COMPRESSION: LazyLock<R5CGamutCompression> =
    LazyLock::new(|| R5CGamutCompression::new(*TO_BT709, log2, *WHITE, f64::NEG_INFINITY, f64::INFINITY, f64::NAN));

fn log2(scene: f64) -> f64 {
    log_curves::encode(LogCurve::CanonLog2, scene * 0.9)
}

#[test]
fn neutral_and_non_visible_colours_are_left_to_the_caller() {
    assert!(COMPRESSION.try_map(Vector3::new(0.5, 0.5, 0.5)).is_none());
    assert!(COMPRESSION.try_map(Vector3::new(-0.01, -0.002, -0.004)).is_none());
    // Pure Cinema Gamut blue has negative long and medium cone signals.
    assert!(COMPRESSION.try_map(Vector3::new(0.0, 0.0, 4.0)).is_none());
}

#[test]
fn colours_inside_the_gate_keep_the_plain_matrix_result() {
    for (red, green, blue) in [(0.6, 0.4, 0.3), (1.35, 0.4, 0.4), (0.05, 0.09, 0.12)] {
        let source = Vector3::new(red, green, blue);
        let (mapped, compressed) = COMPRESSION.try_map(source).expect("the colour is visible");
        assert!(!compressed);
        assert_eq!(TO_BT709.transform(source), mapped);
    }
}

#[test]
fn light_below_the_source_black_is_dropped_once_a_channel_is_above_it() {
    let (clean, _) = COMPRESSION.try_map(Vector3::new(0.02, 0.4, 0.3)).unwrap();
    let (floor, _) = COMPRESSION.try_map(Vector3::new(0.0, 0.4, 0.3)).unwrap();
    let (signed, _) = COMPRESSION.try_map(Vector3::new(-0.01, 0.4, 0.3)).unwrap();
    assert_eq!(floor, signed);
    assert_ne!(clean, signed);
}

#[test]
fn saturated_colours_are_brought_inside_the_output_code_range() {
    // Reds of rising saturation at one brightness: the plain matrix leaves green further and further below zero.
    for (red, green, blue) in [(2.5, 0.4, 0.4), (2.5, 0.3, 0.3), (2.5, 0.12, 0.12), (2.5, 0.02, 0.02)] {
        let source = Vector3::new(red, green, blue);
        let plain = TO_BT709.transform(source);
        let (mapped, compressed) = COMPRESSION.try_map(source).expect("the colour is visible");
        assert!(compressed);

        // The reference gamut is the code range, so the floor is the linear value of code zero.
        let floor = log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9;
        assert!(dotnet_math::min(mapped.x, dotnet_math::min(mapped.y, mapped.z)) >= floor - 1e-6);
        assert!(mapped.y > plain.y, "The lowest channel should rise.");
        assert!(mapped.x < plain.x, "The highest channel should fall.");
        assert!(mapped.x >= 0.75 * plain.x && mapped.x <= plain.x);
    }
}

#[test]
fn compression_grows_with_saturation_and_reaches_the_boundary() {
    let mut previous = f64::MAX;
    let floor = log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9;
    for low in [0.4, 0.3, 0.2, 0.12, 0.06, 0.02] {
        let (mapped, _) = COMPRESSION.try_map(Vector3::new(2.5, low, low)).expect("the colour is visible");
        assert!(mapped.y <= previous + 1e-9, "Green rose again at {low}.");
        previous = mapped.y;
    }

    // Beyond the knee end the colour lies on the boundary: green sits at the floor of the code range.
    assert!(previous >= floor - 1e-6 && previous <= floor + 1e-4);
}

#[test]
fn the_log2_profiles_use_the_compression_for_visible_colours() {
    // A saturated red that the plain matrix sends below code zero in green.
    let transform = RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    let (red, green, blue) = transform.encode_r5c_bt709_log2(Vector3::new(2.5, 0.12, 0.12));
    let (mapped, _) = COMPRESSION.try_map(Vector3::new(2.5, 0.12, 0.12)).expect("the colour is visible");

    assert_eq!(code(mapped.x), red);
    assert_eq!(code(mapped.y), green);
    assert_eq!(code(mapped.z), blue);
    assert!(green > 0);

    fn code(scene: f64) -> u16 {
        to_u16(dotnet_math::clamp(log2(scene) * f64::from(u16::MAX) + 0.5, 0.0, f64::from(u16::MAX)))
    }
}

#[test]
fn the_log2_formulas_stay_this_close_to_the_users_own_tables() {
    let _state = test_state::shared();
    for (space, file_name, limit) in [
        (RawColorSpace::Bt709, "CinemaGamut_CanonLog2-to-BT709_CanonLog2_V2.bin", 6600.0),
        (RawColorSpace::Bt2020, "CinemaGamut_CanonLog2-to-BT2020_CanonLog2_V2.bin", 6200.0),
        (RawColorSpace::DciP3, "CinemaGamut_CanonLog2-to-DCIP3_CanonLog2_V2.bin", 5950.0),
    ] {
        // Needs the user's own EOS VR Utility; DoubleFish ships none of its files.
        let Some(directory) = raw_color_tables::installed_directory() else {
            println!("the_log2_formulas_stay_this_close_to_the_users_own_tables: skipped, EOS VR Utility is not installed");
            return;
        };
        if !std::path::Path::new(&directory).join(file_name).is_file() {
            println!("the_log2_formulas_stay_this_close_to_the_users_own_tables: skipped, {file_name} is not installed");
            return;
        }
        let Some(table) = RawProfileLut::local_r5c_output_table(space, RawGamma::CanonLog2, Some(&directory)) else {
            println!("the_log2_formulas_stay_this_close_to_the_users_own_tables: skipped, {file_name} does not verify");
            return;
        };

        let expected = table.worker_tables().0;
        let formulas = r5c_output(space, RawGamma::CanonLog2);
        let actual = formulas.worker_tables().0;
        let mut sum = 0.0_f64;
        for i in 0..expected.len() {
            sum += f64::from((i32::from(expected[i]) - i32::from(actual[i])).abs());
        }

        // Mean absolute difference over every node, in 16-bit codes (it was 7320, 6309 and 6745 before).
        let mean = sum / expected.len() as f64;
        println!("the_log2_formulas_stay_this_close_to_the_users_own_tables: {space:?} ran against the installed table, mean difference {mean}");
        assert!(mean >= 0.0 && mean <= limit, "{space:?}: {mean}");
    }
}