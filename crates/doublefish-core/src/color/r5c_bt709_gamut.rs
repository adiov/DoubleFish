//! Port of src/DoubleFish.Core/Color/R5CBt709Gamut.cs.
//!
//! Refines the low-light gamut shoulder of the R5 C's Rec.709 output.

use std::sync::OnceLock;

use super::matrix3x3::Vector3;
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max, min};

fn luminance_stops() -> &'static [f64; 5] {
    static LUMINANCE_STOPS: OnceLock<[f64; 5]> = OnceLock::new();
    LUMINANCE_STOPS.get_or_init(|| {
        [
            cmath::log2(0.004),
            cmath::log2(0.012),
            cmath::log2(0.032),
            cmath::log2(0.085),
            cmath::log2(0.23),
        ]
    })
}

const GAMUT_DISTANCES: [f64; 4] = [0.63, 0.80, 0.93, 1.03];

// A constant and two hue terms at each exposure and gamut distance.
// The response was fitted on generated Bayer colour patches and preserves linear luminance.
#[rustfmt::skip]
const COEFFICIENTS: [f64; 60] = [
    0.01281508291705167, 0.2289387483706528, -0.220723543894094,
    0.001291025135222655, 0.1185315074382987, -0.2554831247151012,
    -0.3001030821060963, 0.7223978716161646, -0.3367916046338782,
    -0.8779962033652547, -0.3105659528909718, 1.090529902217165,

    0.02319297094975653, 0.1154955833180806, 0.03940460405483625,
    -0.1030696213081023, -0.0982409147483036, -0.091670389136285,
    -0.2192424305005443, 0.06417161008862364, -0.04013257811451217,
    -0.4954163267375776, 0.4204719587952688, -0.03697336115418067,

    -0.009740448733033105, -0.01244538131155295, -0.002416837840702182,
    0.01671548037772681, 0.01986198467146301, -0.01623046809734826,
    -0.1350053809626434, 0.04115871681315295, -0.09381098718383535,
    -0.3766405900668461, 0.1413635122376757, -0.3250232506781062,

    -0.02088399743742714, 0.09336454354383029, -0.03791552022286614,
    -0.08537891057686472, 0.01316340863789183, -0.09040667033550226,
    -0.1117965959803745, 0.01098358524421868, -0.06330614624618081,
    -0.07861863631400663, 0.008621689710156703, -0.1099704924044695,

    0.03766960441932991, -0.05689321917124527, 0.06304428808458211,
    -0.05233263569126106, 0.009677733319355841, -0.08269911641842098,
    -0.06234630403658287, 0.01082845951364237, -0.06088788439820057,
    -0.1072107425805139, -0.09104887327040945, -0.2234363108718399,
];

pub(crate) fn refine(source: Vector3, linear: Vector3, mapped: Vector3, luminance: f64, minimum: f64) -> Vector3 {
    if luminance <= 0.002 || luminance >= 0.28 {
        return mapped;
    }

    let distance = 1.0 - minimum / luminance;
    let source_minimum = min(source.x, min(source.y, source.z));
    let weight = smooth_step((distance - 0.59) / 0.14)
        * smooth_step((1.06 - distance) / 0.12)
        * smooth_step((luminance - 0.002) / 0.003)
        * smooth_step((0.28 - luminance) / 0.10)
        * smooth_step((source_minimum + 0.002) / 0.004);
    if weight == 0.0 {
        return mapped;
    }

    let red = linear.x - luminance;
    let green = linear.y - luminance;
    let blue = linear.z - luminance;
    let hue_length = (red * red + blue * blue).sqrt();
    if hue_length == 0.0 {
        return mapped;
    }

    let (exposure, exposure_fraction) = find_interval(luminance_stops(), cmath::log2(luminance));
    let (boundary, boundary_fraction) = find_interval(&GAMUT_DISTANCES, distance);
    let cosine = red / hue_length;
    let sine = blue / hue_length;
    let low = lerp(
        hue(exposure, boundary, cosine, sine),
        hue(exposure, boundary + 1, cosine, sine),
        boundary_fraction,
    );
    let high = lerp(
        hue(exposure + 1, boundary, cosine, sine),
        hue(exposure + 1, boundary + 1, cosine, sine),
        boundary_fraction,
    );
    let mut adjustment = weight * lerp(low, high, exposure_fraction);
    let limit = 0.013 / max(red.abs(), max(green.abs(), blue.abs()));
    adjustment = clamp(adjustment, -limit, limit);
    Vector3::new(
        mapped.x + adjustment * red,
        mapped.y + adjustment * green,
        mapped.z + adjustment * blue,
    )
}

fn hue(exposure: usize, boundary: usize, cosine: f64, sine: f64) -> f64 {
    let offset = (exposure * GAMUT_DISTANCES.len() + boundary) * 3;
    COEFFICIENTS[offset] + COEFFICIENTS[offset + 1] * cosine + COEFFICIENTS[offset + 2] * sine
}

fn find_interval(stops: &[f64], value: f64) -> (usize, f64) {
    for i in 1..stops.len() {
        if value <= stops[i] {
            return (
                i - 1,
                clamp((value - stops[i - 1]) / (stops[i] - stops[i - 1]), 0.0, 1.0),
            );
        }
    }
    (stops.len() - 2, 1.0)
}

fn lerp(a: f64, b: f64, fraction: f64) -> f64 {
    a + (b - a) * fraction
}

fn smooth_step(value: f64) -> f64 {
    let value = clamp(value, 0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

/// Comparisons with the C# through the oracle (see `r5c_output_color::oracle_tests`).
#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_output_color::oracle_tests::{read_cases, same_vector, Tally};
    use super::*;

    #[test]
    fn refine_matches_the_oracle() {
        let Some(cases) = read_cases("bt709_gamut_refine") else {
            return;
        };
        let mut tally = Tally::new("r5c_bt709_gamut::refine");
        for mut case in cases {
            let (source, linear, mapped, luminance, minimum, expected) =
                (case.v(), case.v(), case.v(), case.f(), case.f(), case.v());
            case.finish();
            let actual = refine(source, linear, mapped, luminance, minimum);
            tally.add(same_vector(expected, actual), || {
                format!("{linear:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }
}
