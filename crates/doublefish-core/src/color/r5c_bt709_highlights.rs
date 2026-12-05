//! Port of src/DoubleFish.Core/Color/R5CBt709Highlights.cs.
//!
//! Refines the display roll-off of warm highlights in the R5 C full-quality BT.709 render.

use std::sync::OnceLock;

use super::matrix3x3::{Matrix3x3, Vector3};
use super::numeric::to_u16;
use super::rgb_color_space::RgbColorSpace;
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max};

fn bt709_to_xyz() -> &'static Matrix3x3 {
    static BT709_TO_XYZ: OnceLock<Matrix3x3> = OnceLock::new();
    BT709_TO_XYZ.get_or_init(|| RgbColorSpace::BT709.create_rgb_to_xyz_matrix())
}

// A code-luminance shift and a chroma gain fitted on independent bright Bayer colours.
// Terms are in order of total degree in exposure, relative luminance and relative minimum.
// Each entry is (shift, chroma).
#[rustfmt::skip]
const RESPONSE: [(f64, f64); 20] = [
    (-0.0054084130662362473, 0.12293515045402914),
    (0.037045160348711408, -0.035440565597776419),
    (0.037019924799482573, -0.2032962489631335),
    (-0.035485822557760595, 0.018733687409994738),
    (-0.0085255648719246586, 0.075752710125908479),
    (0.024404236901410251, -0.095430697028449918),
    (0.066172183526093414, -0.94942025028752119),
    (0.037919767453144751, -0.25192394361138687),
    (0.056529652299667756, -0.73316694749508649),
    (-0.26400529242926524, 1.3949982364282159),
    (0.014719740490710141, -0.059305296566131184),
    (-0.081344873982715074, 0.18646314140140144),
    (-0.034316605126585201, 0.30421770141564647),
    (0.041775365016516894, -0.07448206516180142),
    (-0.030251288659539438, 0.41560638141320799),
    (-0.21672030968486938, 1.1226063541460642),
    (-0.066349825272558338, 0.24203000607213268),
    (0.13072132172736581, -0.21609891625601704),
    (-0.20980375692119008, 0.48755184222875819),
    (0.4999538319411625, -1.3922488575579666),
];

/// `existing` and the result are (red, green, blue) codes.
pub(crate) fn refine(linear: Vector3, luma: f64, minimum: f64, existing: (u16, u16, u16)) -> (u16, u16, u16) {
    let peak = max(linear.x, max(linear.y, linear.z));
    if minimum <= 0.0 || minimum >= 1.0 || peak == linear.z || peak <= 0.72 || peak >= 6.0 {
        return existing;
    }

    let relative_minimum = minimum / peak;
    let weight = smooth((peak - 0.72) / 0.13)
        * smooth((6.0 - peak) / 3.0)
        * smooth((relative_minimum - 0.015) / 0.10)
        * smooth((1.0 - relative_minimum - 0.025) / 0.10);
    if weight == 0.0 {
        return existing;
    }

    let exposure = clamp(cmath::log2(peak), -1.1, 3.1);
    let relative_luma = clamp(luma / peak, 0.0, 1.0);
    let (shift, chroma) = evaluate(exposure, relative_luma, relative_minimum);
    let red = continuous_sdr(linear.x);
    let green = continuous_sdr(linear.y);
    let blue = continuous_sdr(linear.z);
    let bt709_to_xyz = bt709_to_xyz();
    let signal_luma = bt709_to_xyz.m21 * red + bt709_to_xyz.m22 * green + bt709_to_xyz.m23 * blue;

    let adjust = |code: u16, signal: f64| -> u16 {
        let delta = weight * clamp(shift + chroma * (signal - signal_luma), -0.5, 0.5);
        to_u16(clamp(
            (f64::from(code) + delta * f64::from(u16::MAX)).round_ties_even(),
            0.0,
            f64::from(u16::MAX),
        ))
    };

    (existing.0, adjust(existing.1, green), adjust(existing.2, blue))
}

/// The result is (shift, chroma).
fn evaluate(exposure: f64, luminance: f64, minimum: f64) -> (f64, f64) {
    let terms: [f64; 20] = [
        1.0,
        exposure,
        luminance,
        minimum,
        exposure * exposure,
        exposure * luminance,
        exposure * minimum,
        luminance * luminance,
        luminance * minimum,
        minimum * minimum,
        exposure * exposure * exposure,
        exposure * exposure * luminance,
        exposure * exposure * minimum,
        exposure * luminance * luminance,
        exposure * luminance * minimum,
        exposure * minimum * minimum,
        luminance * luminance * luminance,
        luminance * luminance * minimum,
        luminance * minimum * minimum,
        minimum * minimum * minimum,
    ];
    let mut shift = 0.0;
    let mut chroma = 0.0;
    for i in 0..terms.len() {
        shift += terms[i] * RESPONSE[i].0;
        chroma += terms[i] * RESPONSE[i].1;
    }

    (shift, chroma)
}

// The chroma estimate uses the continuous BT.709 signal before clipping at white.
fn continuous_sdr(scene: f64) -> f64 {
    const ALPHA: f64 = 1.09929682680944;
    const BETA: f64 = 0.018053968510807;
    if scene < BETA {
        4.5 * scene
    } else {
        ALPHA * cmath::pow(scene, 0.45) - (ALPHA - 1.0)
    }
}

fn smooth(weight: f64) -> f64 {
    let x = clamp(weight, 0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Comparisons with the C# through the oracle (see `r5c_output_color::oracle_tests`).
#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_output_color::oracle_tests::{read_cases, Tally};
    use super::*;

    #[test]
    fn refine_matches_the_oracle() {
        let Some(cases) = read_cases("bt709_highlights_refine") else {
            return;
        };
        let mut tally = Tally::new("r5c_bt709_highlights::refine");
        for mut case in cases {
            let (linear, luma, minimum, existing, expected) = (case.v(), case.f(), case.f(), case.t(), case.t());
            case.finish();
            let actual = refine(linear, luma, minimum, existing);
            tally.add(expected == actual, || {
                format!("{linear:?} {existing:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }
}
