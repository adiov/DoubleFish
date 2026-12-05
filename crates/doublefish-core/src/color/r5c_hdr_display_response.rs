//! Port of src/DoubleFish.Core/Color/R5CHdrDisplayResponse.cs.
//!
//! Generates the quantized display response for BT.2020 HDR in EOS R5 C MP4 footage. The file
//! also holds the record `R5CDisplaySpline`, as the C# file does.

use std::sync::OnceLock;

use super::{Error, Result};
use crate::api::BuiltInColorTransform;
use crate::support::{cmath, dotnet_math};

const SIGNAL_MAXIMUM: i32 = 1023;
const LINEAR_MAXIMUM: i32 = 16383;
const DISPLAY_PEAK: i32 = 1021;
const DISPLAY_TOE: i32 = 1;
const DISPLAY_SHOULDER: i32 = 16243;

// The splines fit the smooth residual of each transfer against local reference measurements.
// They store coefficients for the curves rather than sampled image data or lookup-table entries.
static PQ_CORRECTION: R5CDisplaySpline = R5CDisplaySpline::new(65.0, 782.0, &[
        -4.219847488708, -0.530165398348, 2.058509814425, 4.218547128206, 5.897492880093,
        7.642323550034, 9.111421915468, 10.366329454416, 11.277028870099, 12.074287348040,
        13.008671579360, 13.924688037106, 14.618841068870, 15.590650170887, 16.351727669260,
        16.950869060073, 17.857359621385, 18.334477841843, 18.997997337973, 19.389638010325,
        19.965650543071, 20.083746073782, 20.394828050256, 20.243680095139, 20.569955345967,
        19.760403698482, 19.325803427736, 18.951768265591, 17.806511922009, 16.594790243976,
        14.924959150955, 13.656180030775, 10.857061039777, 9.197547980910, 5.876681065641,
        2.944924361072, -0.618595935570, -4.428451411942, -8.752745570968, -13.588179227481,
        -18.562885846404, -24.218467735895, -29.688167515690, -36.248139439315, -42.457752139398,
        -49.329944272821, -55.961818169301, -62.487288867895, -69.436579263375, -75.192796758846,
        -81.096737710403, -85.447454066221, -88.808422347864, -90.383835786007, -89.846436340354,
        -86.230634942722, -78.842520828324, -67.251379443327, -49.633082554675, -24.769152648322,
        7.787701561636, 51.724148553735, 107.845771501513, 178.410878156189, 268.652746747479,
        378.984197752138, 518.255173962125,
    ]);

static HLG_CORRECTIONS: [R5CDisplaySpline; 4] = [
    R5CDisplaySpline::new(76.0, 501.0, &[
        2.045385965160, -0.215736708413, 0.125236290025, 0.003578780495, 0.094545104151,
        0.229716455475, 0.209655613826, 0.254213113747, 0.691623065511, -1.540833877832,
    ]),
    R5CDisplaySpline::new(502.0, 842.0, &[
        1.197858923454, 0.172977512580, 0.828026610072, 1.507422951156, 2.557301897815,
        4.166230934384, 6.473816657457, 10.044518551623, 14.895297494524, 24.115631879085,
    ]),
    R5CDisplaySpline::new(843.0, 930.0, &[
        16.536332187140, 13.856919162199, 20.972315030314, 43.023812384907, 83.097474003342,
        144.018176882045, 230.364522997411, 348.181384016905, 501.918949701053, 700.277292240186,
        951.485532692766, 1267.443824555717, 1659.970010748817, 2145.868296815379, 2745.606697118496,
        3478.530464134692,
    ]),
    R5CDisplaySpline::new(931.0, 961.0, &[
        2534.847901552454, 2866.338331946666, 3208.475241504605, 3561.473471369579, 3926.337219637422,
        4303.216789746277, 4691.808503146925, 5093.821885855728, 5507.892530945415, 5936.095023618047,
        6376.185044756173, 6836.363152505544,
    ]),
];

static DISPLAY_CURVE: R5CDisplaySpline = R5CDisplaySpline::new(0.0155041865359653, 5.54046665910161, &[
        -13.723032303508, 2.746066807412, 15.527970452260, 30.079035466871, 44.867722926383,
        60.730573277384, 76.605340510130, 93.407483864969, 109.749519411390, 126.258199552672,
        142.603294401404, 159.307058598176, 175.984214631152, 193.331367220856, 210.601938177309,
        228.523886212792, 246.662397524355, 265.177683467935, 284.117197284204, 303.628689165038,
        323.333342237710, 343.866936160461, 364.400077035102, 385.815945435981, 407.450151486679,
        429.808193995678, 452.338327113462, 475.696343730403, 498.217120332603, 519.717179766209,
        540.953637409771, 561.425322707872, 581.517887413013, 601.177044444505, 620.477059422172,
        639.347969791275, 657.954269646079, 676.082610113270, 693.971133206884, 711.401366775608,
        728.529480795420, 745.202655505495, 761.529251423597, 777.448336803128, 792.877926784786,
        807.964290287497, 822.523314334787, 836.680145589448, 850.319991536839, 863.542127242940,
        876.240806395782, 888.490143946814, 900.255298036980, 911.547573671178, 922.386487602078,
        932.789712210946, 942.765659825113, 952.357476928244, 961.581994014851, 970.500971071369,
        979.131187161193, 987.564718978026, 995.813374450008, 1004.027520422144, 1012.157778306222,
        1020.569081709080, 1028.143984861407,
    ]);

static DISPLAY_RESPONSE: OnceLock<Vec<f32>> = OnceLock::new();

/// The decoder of the transfer (1024 entries, a new table on every call as in the C#) and the
/// shared display response (16384 entries).
///
/// # Errors
/// [`Error::ArgumentOutOfRange`] for a transform that is not one of the two BT.2020 HDR ones.
pub(crate) fn build(transform: BuiltInColorTransform) -> Result<(Vec<f32>, &'static [f32])> {
    let decode = match transform {
        BuiltInColorTransform::Bt2020PqToRec709 => build_decoder(std::slice::from_ref(&PQ_CORRECTION), decode_pq),
        BuiltInColorTransform::Bt2020HlgToRec709 => build_decoder(&HLG_CORRECTIONS, decode_hlg),
        _ => {
            // `new ArgumentOutOfRangeException(nameof(transform), transform, message)`.
            let new_line = if cfg!(windows) { "\r\n" } else { "\n" };
            return Err(Error::ArgumentOutOfRange(format!(
                "Expected a BT.2020 HDR transform. (Parameter 'transform'){new_line}Actual value was {transform:?}."
            )));
        }
    };
    Ok((decode, display_response()))
}

/// The display response shared by the two HDR transforms: 16384 entries in 0..=1, indexed by the
/// rounded 14-bit linear code. (`DisplayResponse.Value` in the C#; public for the GPU side.)
pub fn display_response() -> &'static [f32] {
    DISPLAY_RESPONSE.get_or_init(build_display_response)
}

fn build_decoder(corrections: &[R5CDisplaySpline], decode: fn(i32) -> f64) -> Vec<f32> {
    let mut values = vec![0.0_f32; (SIGNAL_MAXIMUM + 1) as usize];
    let mut previous = 0;
    for correction in corrections {
        for i in correction.start as i32..=correction.end as i32 {
            let code = (decode(i) + correction.evaluate(f64::from(i))).round_ties_even() as i32;
            previous = code.clamp(previous, LINEAR_MAXIMUM);
            values[i as usize] = previous as f32;
        }
    }

    let last = corrections[corrections.len() - 1].end as i32;
    values[(last + 1) as usize..].fill(LINEAR_MAXIMUM as f32);
    values
}

fn build_display_response() -> Vec<f32> {
    let mut values = vec![0.0_f32; (LINEAR_MAXIMUM + 1) as usize];
    let mut previous = 0;
    for i in DISPLAY_TOE..=DISPLAY_SHOULDER {
        let code = DISPLAY_CURVE.evaluate(cmath::ln(1.0 + f64::from(i) / 64.0)).round_ties_even() as i32;
        previous = code.clamp(previous, DISPLAY_PEAK);
        values[i as usize] = previous as f32 / SIGNAL_MAXIMUM as f32;
    }

    values[(DISPLAY_SHOULDER + 1) as usize..].fill(DISPLAY_PEAK as f32 / SIGNAL_MAXIMUM as f32);
    values
}

fn decode_pq(code: i32) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let root = cmath::pow(f64::from(code) / f64::from(SIGNAL_MAXIMUM), 1.0 / M2);
    let linear = cmath::pow(dotnet_math::max(root - C1, 0.0) / (C2 - C3 * root), 1.0 / M1);
    linear * (f64::from(LINEAR_MAXIMUM) / 0.116)
}

fn decode_hlg(code: i32) -> f64 {
    const A: f64 = 0.17883277;
    const B: f64 = 1.0 - 4.0 * A;
    let c = 0.5 - A * cmath::ln(4.0 * A);
    let signal = f64::from(code - 64) / 876.0;
    let linear = if signal <= 0.5 { signal * signal / 3.0 } else { (cmath::exp((signal - c) / A) + B) / 12.0 };
    linear * 8608.0
}

/// A uniform cubic B-spline over `start..=end`, given by its control coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct R5CDisplaySpline {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) coefficients: &'static [f64],
}

impl R5CDisplaySpline {
    pub(crate) const fn new(start: f64, end: f64, coefficients: &'static [f64]) -> R5CDisplaySpline {
        R5CDisplaySpline { start, end, coefficients }
    }

    pub(crate) fn evaluate(&self, value: f64) -> f64 {
        let count = self.coefficients.len() as i32;
        let position = 1.0 + (value - self.start) * f64::from(count - 3) / (self.end - self.start);
        let center = position as i32;
        let mut result = 0.0;
        // The C# sums wrap silently for a position outside the range of `int`; the loop is then empty.
        let first = center.wrapping_sub(1).max(0);
        let last = center.wrapping_add(2).min(count - 1);
        let mut i = first;
        while i <= last {
            let distance = (position - f64::from(i)).abs();
            let weight = if distance < 1.0 {
                (4.0 - 6.0 * distance * distance + 3.0 * distance * distance * distance) / 6.0
            } else if distance < 2.0 {
                (2.0 - distance) * (2.0 - distance) * (2.0 - distance) / 6.0
            } else {
                0.0
            };
            result += self.coefficients[i as usize] * weight;
            i += 1;
        }
        result
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_avc_vertical_filter::oracle_support::{assert_same_f32, folder, read_f32};
    use super::*;

    #[test]
    fn tables_match_the_csharp_tables_bit_for_bit() {
        let Some(folder) = folder("tables_match_the_csharp_tables_bit_for_bit") else {
            return;
        };
        let (pq, display) = build(BuiltInColorTransform::Bt2020PqToRec709).unwrap();
        let (hlg, hlg_display) = build(BuiltInColorTransform::Bt2020HlgToRec709).unwrap();
        assert_eq!(1024, pq.len());
        assert_eq!(16384, display.len());
        assert!(std::ptr::eq(display, hlg_display));
        assert_same_f32("hdr_pq_decode", &read_f32(&folder, "hdr_pq_decode"), &pq);
        assert_same_f32("hdr_hlg_decode", &read_f32(&folder, "hdr_hlg_decode"), &hlg);
        assert_same_f32("hdr_display", &read_f32(&folder, "hdr_display"), display);
    }

    #[test]
    fn other_transforms_are_refused_with_the_csharp_message() {
        let error = build(BuiltInColorTransform::CanonLog3Rec709ToRec709).unwrap_err();
        assert!(matches!(error, Error::ArgumentOutOfRange(_)));
        let Some(folder) = folder("other_transforms_are_refused_with_the_csharp_message") else {
            return;
        };
        if cfg!(windows) {
            let expected = std::fs::read_to_string(folder.join("hdr_build_error.txt")).unwrap();
            assert_eq!(expected.trim_start_matches('\u{feff}'), error.to_string());
        }
    }
}
