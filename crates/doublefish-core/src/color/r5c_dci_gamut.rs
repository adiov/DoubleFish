//! Port of src/DoubleFish.Core/Color/R5CDciGamut.cs.
//!
//! Fits lightness, radial chroma and angular chroma adjustments near the
//! R5 C's positive P3 gamut from independently generated colour rays.

use std::sync::OnceLock;

use super::matrix3x3::Vector3;
use super::numeric::to_u16;
use super::r5c_dci_gamut_coefficients::COEFFICIENTS;
use super::r5c_output_color;
use super::raw_transfer;
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max, min};

const HUE_KNOTS: i32 = 12;
const EXPOSURE_KNOTS: i32 = 5;
const CALIBRATION_WHITE: f64 = 0.9;

fn log_levels() -> &'static [f64; 5] {
    static LOG_LEVELS: OnceLock<[f64; 5]> = OnceLock::new();
    LOG_LEVELS.get_or_init(|| {
        [
            cmath::log2(0.008),
            cmath::log2(0.023),
            cmath::log2(0.065),
            cmath::log2(0.18),
            cmath::log2(0.54),
        ]
    })
}

// A limited-range correction fitted to synthetic signed highlights.
#[rustfmt::skip]
const SHALLOW_HIGHLIGHT_ADJUSTMENTS: [Vector3; 3] = [
    Vector3::new(1009.77284514, 2423.73488409, 215.40666551),
    Vector3::new(5859.11711153, 4590.54577692, -894.73775833),
    Vector3::new(10414.13705778, 4733.41157755, 11704.58117831),
];
#[rustfmt::skip]
const DEEP_HIGHLIGHT_ADJUSTMENTS: [Vector3; 3] = [
    Vector3::new(-9657.55328086, 5422.55594360, 5083.13379368),
    Vector3::new(-25930.17788545, 1408.37502795, -3554.98975467),
    Vector3::new(-18171.71765647, 494.53228802, -11339.67220179),
];

/// `baseline` and the result are (red, green, blue) codes.
pub(crate) fn refine(
    p3: Vector3,
    weights: Vector3,
    luma: f64,
    minimum: f64,
    baseline: (u16, u16, u16),
) -> (u16, u16, u16) {
    if luma <= 0.0 {
        return baseline;
    }

    let maximum = max(p3.x, max(p3.y, p3.z));
    if maximum - minimum <= 1.5e-6 * max(1e-5, maximum) {
        return baseline;
    }

    let saturation = clamp(1.0 - minimum / luma, 0.0, 2.0);
    // The calibration charts express relative scene values in units of
    // a 90% white. Hue and saturation need no change of scale.
    let chart_luma = luma / CALIBRATION_WHITE;
    let chart_maximum = maximum / CALIBRATION_WHITE;
    let strength = smooth_step((minimum + 0.11 * luma) / (0.20 * luma))
        * smooth_step(chart_luma / 0.009)
        * (1.0 - smooth_step((chart_maximum - 1.05) / 2.20))
        * (1.0 - smooth_step((saturation - 1.0) / 0.35));
    if strength == 0.0 {
        return baseline;
    }

    let x = p3.x - luma;
    let y = p3.y - luma;
    let z = p3.z - luma;
    let radius = (x * x + z * z).sqrt();
    let vx = x / radius;
    let vy = y / radius;
    let vz = z / radius;
    let tangent = Vector3::new(-vz, (vz * weights.x - vx * weights.z) / weights.y, vx);
    let adjustment = sample_knots(cmath::atan2(z, x), cmath::log2(chart_luma), min(1.0, saturation));
    let mut amplitude = strength * min(radius / luma, 2.4) * chart_luma;
    let scene_red = r5c_output_color::decode_limited_dci(baseline.0);
    let scene_green = r5c_output_color::decode_limited_dci(baseline.1);
    let scene_blue = r5c_output_color::decode_limited_dci(baseline.2);
    // Preserve the established linear toe where a warm colour's weakest channel would be lifted.
    if scene_blue <= scene_green
        && scene_red > scene_green
        && adjustment.x + vz * adjustment.y + tangent.z * adjustment.z > 0.0
    {
        amplitude *= smooth_step((scene_blue - raw_transfer::DCI_TOE_EDGE) / 0.008);
    }

    let bound = 0.30 * clamp(max(scene_red, max(scene_green, scene_blue)), 0.002, 1.5);

    let adjust = |original: u16, scene: f64, radial: f64, angular: f64| -> u16 {
        let delta = amplitude * (adjustment.x + radial * adjustment.y + angular * adjustment.z);
        if delta == 0.0 {
            original
        } else {
            r5c_output_color::encode_limited_dci(scene + clamp(delta, -bound, bound))
        }
    };

    (
        adjust(baseline.0, scene_red, vx, tangent.x),
        adjust(baseline.1, scene_green, vy, tangent.y),
        adjust(baseline.2, scene_blue, vz, tangent.z),
    )
}

/// `output` and the result are (red, green, blue) codes.
pub(crate) fn restore_signed_highlight(
    p3: Vector3,
    luma: f64,
    minimum: f64,
    output: (u16, u16, u16),
) -> (u16, u16, u16) {
    let maximum = max(p3.x, max(p3.y, p3.z));
    const START: f64 = 0.55 * CALIBRATION_WHITE;
    const WIDTH: f64 = 0.58 * CALIBRATION_WHITE;
    if minimum >= 0.0 || maximum <= START {
        return output;
    }

    // Recover some of the gamut excursion in bright colours before limited-range interpolation.
    let strength = 0.55 * smooth_step((maximum - START) / WIDTH);
    let excess = -minimum * (0.4 / CALIBRATION_WHITE);
    let restore = |code: u16| -> u16 {
        let scene = max(0.0, r5c_output_color::decode_limited_dci(code));
        let target = r5c_output_color::encode_limited_dci(scene + excess);
        to_u16((f64::from(code) + strength * f64::from(i32::from(target) - i32::from(code))).round_ties_even())
    };
    let restored = (restore(output.0), restore(output.1), restore(output.2));

    let peak = maximum / CALIBRATION_WHITE;
    let depth = -minimum / maximum;
    let correction_strength = smooth_step((peak - 0.55) / 0.45)
        * smooth_step(depth / 0.12)
        * smooth_step((4.0 - depth) / 1.5)
        * smooth_step(luma / (0.10 * CALIBRATION_WHITE));
    if correction_strength == 0.0 {
        return restored;
    }

    let depth_weight = clamp((depth - 0.035) / (0.62 - 0.035), 0.0, 1.0);
    let exposure = cmath::log2(peak);
    let lower_interval = peak < 1.65;
    let interval = if lower_interval { 0 } else { 1 };
    let low = cmath::log2(if lower_interval { 0.65 } else { 1.65 });
    let high = cmath::log2(if lower_interval { 1.65 } else { 5.5 });
    let exposure_weight = clamp((exposure - low) / (high - low), 0.0, 1.0);
    let lower = interpolate(
        SHALLOW_HIGHLIGHT_ADJUSTMENTS[interval],
        DEEP_HIGHLIGHT_ADJUSTMENTS[interval],
        depth_weight,
    );
    let upper = interpolate(
        SHALLOW_HIGHLIGHT_ADJUSTMENTS[interval + 1],
        DEEP_HIGHLIGHT_ADJUSTMENTS[interval + 1],
        depth_weight,
    );
    let offset = interpolate(lower, upper, exposure_weight);

    let adjust = |code: u16, delta: f64| -> u16 {
        to_u16(clamp(
            (f64::from(code) + clamp(correction_strength * delta, -9000.0, 9000.0)).round_ties_even(),
            0.0,
            f64::from(u16::MAX),
        ))
    };

    (
        adjust(restored.0, offset.x),
        adjust(restored.1, offset.y),
        adjust(restored.2, offset.z),
    )
}

/// `output` and the result are (red, green, blue) codes.
pub(crate) fn refine_warm_blue(
    cinema_gamut: Vector3,
    p3: Vector3,
    luma: f64,
    minimum: f64,
    output: (u16, u16, u16),
) -> (u16, u16, u16) {
    const LOW_LUMA: f64 = 0.020;
    const HIGH_LUMA: f64 = 0.21;
    const BLUE_LIMIT: f64 = 0.028;
    if luma <= LOW_LUMA
        || luma >= HIGH_LUMA
        || minimum <= 0.0
        || minimum != p3.z
        || min(cinema_gamut.x, min(cinema_gamut.y, cinema_gamut.z)) <= 0.0
    {
        return output;
    }

    let relative_blue = p3.z / luma;
    let warmth = cmath::log2(max(0.0003, p3.x) / max(0.0003, p3.y));
    let scene_blue = r5c_output_color::decode_limited_dci(output.2);
    let strength = smooth_step((luma - LOW_LUMA) / (LOW_LUMA * 0.60))
        * smooth_step((HIGH_LUMA - luma) / (HIGH_LUMA * 0.56))
        * smooth_step((warmth - 0.28) / 0.30)
        * smooth_step((1.95 - warmth) / 0.62)
        * smooth_step((0.70 - relative_blue) / 0.23)
        * smooth_step(relative_blue / 0.13)
        * smooth_step((BLUE_LIMIT - scene_blue) / (BLUE_LIMIT * 0.48));
    if strength == 0.0 {
        return output;
    }

    let hue = clamp(warmth, -0.1, 1.9) / 1.2;
    let blue = clamp(relative_blue, 0.0, 0.70) * 1.4;
    let exposure = clamp(cmath::log2(luma / 0.051), -2.2, 2.2) / 1.5;
    let mapped_blue = clamp(scene_blue / luma, -0.2, 0.68);
    // Give the deepest part of the DCI toe a separate response. Both terms were
    // fitted to independently generated warm colour rays.
    let toe = smooth_step((0.010 - scene_blue) / 0.010);
    #[rustfmt::skip]
    let main = 2.3670574619 - 0.0820406358 * hue - 2.8956001512 * blue - 7.5098262009 * exposure -
        5.9721269339 * mapped_blue - 1.7657477348 * hue * hue + 3.2944889719 * hue * blue +
        5.6584198109 * hue * exposure + 8.4206526019 * hue * mapped_blue - 2.4989370300 * blue * blue -
        21.1314347557 * blue * exposure - 8.9046515564 * blue * mapped_blue - 0.3902511146 * exposure * exposure +
        47.1249475760 * exposure * mapped_blue + 17.9746859786 * mapped_blue * mapped_blue;
    #[rustfmt::skip]
    let toe_correction = 8.0304566718 - 10.8456287962 * hue + 18.0781188116 * exposure -
        1.1252250185 * hue * exposure - 29.9138809561 * mapped_blue + 12.9853689292 * blue;
    let code = f64::from(output.2) + 1024.0 * clamp(strength * (main + toe * toe_correction), -2.0, 2.0);
    (
        output.0,
        output.1,
        to_u16(clamp((code + 0.5).floor(), 0.0, f64::from(u16::MAX))),
    )
}

fn sample_knots(angle: f64, log_luma: f64, saturation: f64) -> Vector3 {
    let log_levels = log_levels();
    let phase = angle / (2.0 * std::f64::consts::PI);
    let hue_position = (phase - phase.floor()) * f64::from(HUE_KNOTS);
    let hue_index = hue_position as i32;
    let hue = hue_index % HUE_KNOTS;
    let next_hue = (hue + 1) % HUE_KNOTS;
    let hue_weight = hue_position - f64::from(hue_index);
    let mut exposure = 0;
    while exposure < EXPOSURE_KNOTS - 2 && log_luma > log_levels[(exposure + 1) as usize] {
        exposure += 1;
    }
    let exposure_weight = clamp(
        (log_luma - log_levels[exposure as usize])
            / (log_levels[(exposure + 1) as usize] - log_levels[exposure as usize]),
        0.0,
        1.0,
    );

    let sample_strength = |term: i32| -> Vector3 {
        let first = ((term * HUE_KNOTS + hue) * EXPOSURE_KNOTS + exposure) as usize;
        let second = ((term * HUE_KNOTS + next_hue) * EXPOSURE_KNOTS + exposure) as usize;
        interpolate(
            interpolate(COEFFICIENTS[first], COEFFICIENTS[first + 1], exposure_weight),
            interpolate(COEFFICIENTS[second], COEFFICIENTS[second + 1], exposure_weight),
            hue_weight,
        )
    };

    let base_adjustment = sample_strength(0);
    let saturated_adjustment = sample_strength(1);
    Vector3::new(
        base_adjustment.x + saturation * saturated_adjustment.x,
        base_adjustment.y + saturation * saturated_adjustment.y,
        base_adjustment.z + saturation * saturated_adjustment.z,
    )
}

fn interpolate(a: Vector3, b: Vector3, weight: f64) -> Vector3 {
    Vector3::new(
        a.x + weight * (b.x - a.x),
        a.y + weight * (b.y - a.y),
        a.z + weight * (b.z - a.z),
    )
}

fn smooth_step(value: f64) -> f64 {
    let t = clamp(value, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Comparisons with the C# through the oracle (see `r5c_output_color::oracle_tests`).
#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_output_color::oracle_tests::{read_cases, Tally};
    use super::*;

    #[test]
    fn refine_matches_the_oracle() {
        let Some(cases) = read_cases("dci_gamut_refine") else {
            return;
        };
        let mut tally = Tally::new("r5c_dci_gamut::refine");
        for mut case in cases {
            let (p3, weights, luma, minimum, baseline, expected) =
                (case.v(), case.v(), case.f(), case.f(), case.t(), case.t());
            case.finish();
            let actual = refine(p3, weights, luma, minimum, baseline);
            tally.add(expected == actual, || {
                format!("{p3:?} {baseline:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn restore_signed_highlight_matches_the_oracle() {
        let Some(cases) = read_cases("dci_gamut_restore_signed_highlight") else {
            return;
        };
        let mut tally = Tally::new("r5c_dci_gamut::restore_signed_highlight");
        for mut case in cases {
            let (p3, luma, minimum, output, expected) = (case.v(), case.f(), case.f(), case.t(), case.t());
            case.finish();
            let actual = restore_signed_highlight(p3, luma, minimum, output);
            tally.add(expected == actual, || {
                format!("{p3:?} {output:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn refine_warm_blue_matches_the_oracle() {
        let Some(cases) = read_cases("dci_gamut_refine_warm_blue") else {
            return;
        };
        let mut tally = Tally::new("r5c_dci_gamut::refine_warm_blue");
        for mut case in cases {
            let (cinema_gamut, p3, luma, minimum, output, expected) =
                (case.v(), case.v(), case.f(), case.f(), case.t(), case.t());
            case.finish();
            let actual = refine_warm_blue(cinema_gamut, p3, luma, minimum, output);
            tally.add(expected == actual, || {
                format!("{p3:?} {output:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }
}
