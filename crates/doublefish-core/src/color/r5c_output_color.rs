//! Port of src/DoubleFish.Core/Color/R5COutputColor.cs.
//!
//! Refines the generated colour looks for EOS R5 C dual-fisheye footage.

use super::log_curves::{self, LogCurve};
use super::matrix3x3::Vector3;
use super::numeric::to_u16;
use super::raw_transfer;
use crate::api::RawColorSpace;
use crate::support::dotnet_math::{clamp, max, min};

const VIDEO_BLACK: f64 = 4096.0;
const VIDEO_SPAN: f64 = 56064.0;
const BT709_LUMA: Vector3 = Vector3::new(0.212639, 0.715169, 0.072192);

// Regularized fit of the observed colour residual on one R5 C source frame
// and synthetic flat tiles. Each vector holds the three output channel
// coefficients for one chroma term. The chroma terms vanish on the neutral axis.
#[rustfmt::skip]
const BT709_LOG2: [Vector3; 2] = [
    Vector3::new(0.003852152, 0.074477537, -0.000383929),
    Vector3::new(-0.012550540, -0.008168335, 0.004289608),
];

#[rustfmt::skip]
const BT709_OUTPUT: [Vector3; 16] = [
    Vector3::new(-0.044300729, -0.034239139, -0.008433813),
    Vector3::new(-0.021195233, 0.040514200, -0.010645055),
    Vector3::new(-0.010027278, 0.076377434, 0.056994761),
    Vector3::new(0.056685906, 0.008451159, 0.032113205),
    Vector3::new(-0.036294092, 0.022452820, 0.040421565),
    Vector3::new(0.054141608, -0.067850922, -0.090616341),
    Vector3::new(0.084860136, 0.014310674, -0.019062645),
    Vector3::new(-0.071430963, 0.082556032, 0.050204328),
    Vector3::new(0.042384041, 0.017891271, -0.020930070),
    Vector3::new(-0.052516013, 0.006603494, -0.004051481),
    Vector3::new(-0.020854914, 0.094639496, 0.063440972),
    Vector3::new(0.113677939, 0.004612749, 0.048227477),
    Vector3::new(-0.099192236, 0.186748480, -0.012115744),
    Vector3::new(0.193969066, 0.043357029, -0.012162864),
    Vector3::new(0.012442811, -0.008574905, 0.000173010),
    Vector3::new(0.083237459, 0.012970427, 0.011929231),
];

#[rustfmt::skip]
const BT2020_LOG2: [Vector3; 16] = [
    Vector3::new(0.023439451, 0.014040339, 0.031702830),
    Vector3::new(-0.006008673, -0.084882781, -0.230154639),
    Vector3::new(0.082114010, -0.028710736, 0.027842356),
    Vector3::new(0.038814590, -0.013395227, 0.013330789),
    Vector3::new(-0.027187342, -0.170040419, -0.008137397),
    Vector3::new(0.086212841, -0.032281977, -0.091814286),
    Vector3::new(-0.019601087, -0.117079008, -0.098869070),
    Vector3::new(-0.146493379, -0.069833458, -0.024120861),
    Vector3::new(0.028577643, -0.073108794, 0.021301122),
    Vector3::new(-0.031202896, -0.006968840, -0.034207825),
    Vector3::new(0.048887788, 0.272024620, -0.249835054),
    Vector3::new(-0.036749159, 0.009530775, -0.013761082),
    Vector3::new(0.374250390, -0.253054018, -0.044529022),
    Vector3::new(-0.400093180, 0.067346660, -0.051031369),
    Vector3::new(-0.040741533, 0.041217845, -0.119942718),
    Vector3::new(-0.116680146, 0.019909372, -0.031457816),
];

#[rustfmt::skip]
const BT2020_OUTPUT: [Vector3; 16] = [
    Vector3::new(-0.010308579, -0.003368972, 0.010071962),
    Vector3::new(0.052508706, 0.047616643, 0.001914956),
    Vector3::new(-0.019941714, 0.013298802, -0.019995214),
    Vector3::new(0.003180484, 0.000798578, -0.006841693),
    Vector3::new(-0.043015830, 0.027127821, -0.006266826),
    Vector3::new(-0.010244766, 0.030338930, 0.030626627),
    Vector3::new(-0.051625762, 0.013444089, 0.006084836),
    Vector3::new(-0.023634918, 0.018736902, 0.026061126),
    Vector3::new(0.073841213, -0.012165868, -0.050417546),
    Vector3::new(0.005596785, 0.003832937, 0.017210156),
    Vector3::new(0.026875489, -0.026692590, -0.016649984),
    Vector3::new(0.021741402, 0.000557575, 0.019193326),
    Vector3::new(-0.251632578, 0.139994839, -0.081963453),
    Vector3::new(0.182281470, -0.016823029, 0.001472220),
    Vector3::new(0.001032765, -0.027371704, 0.007997085),
    Vector3::new(0.026491556, 0.026190936, 0.015412525),
];

#[rustfmt::skip]
const CMT709_LOG2: [Vector3; 16] = [
    Vector3::new(0.195460480, 0.082966809, 0.670240335),
    Vector3::new(0.103568496, 0.385959829, 0.033058090),
    Vector3::new(-0.128493672, 0.487538345, -0.372724463),
    Vector3::new(0.539616125, -0.054300296, 0.027305584),
    Vector3::new(-0.049877312, -0.328251055, -0.384010080),
    Vector3::new(0.280825384, -0.352653425, 0.049195189),
    Vector3::new(-0.268079056, -0.103819139, -0.217452283),
    Vector3::new(-0.230255085, 0.037461426, -0.131156852),
    Vector3::new(-0.319749040, -0.003682154, -0.134262367),
    Vector3::new(-0.105216685, 0.437986484, 0.418165584),
    Vector3::new(-0.204648569, 1.060230095, -0.576940189),
    Vector3::new(0.509138997, 0.150990881, 0.057671371),
    Vector3::new(0.325584470, -0.474405925, -0.059381414),
    Vector3::new(-0.899524988, 0.215473391, -0.240369841),
    Vector3::new(-0.408780030, 0.494795188, -0.552029858),
    Vector3::new(-0.153130491, 0.342793985, 0.092105465),
];

#[rustfmt::skip]
const CMT709_OUTPUT: [Vector3; 2] = [
    Vector3::new(-0.153136771, 0.105346321, -0.213804013),
    Vector3::new(-0.095808832, 0.065980785, 0.011962904),
];

// The additive tone correction is fitted to separate neutral sensor tiles.
// The same scalar curve maps each channel without adding a colour cast.
// Each entry is (Canon Log 2 code, residual).
#[rustfmt::skip]
const CMT709_TONE: [(f64, f64); 14] = [
    (0.000, 0.000000000),
    (0.020, -0.003065474),
    (0.045, -0.008629698),
    (0.075, 0.000299374),
    (0.120, 0.000437433),
    (0.200, -0.009039856),
    (0.280, 0.007177190),
    (0.380, 0.000737722),
    (0.480, -0.005131429),
    (0.580, -0.003757738),
    (0.680, 0.002886306),
    (0.780, -0.007042464),
    (0.880, -0.004055549),
    (0.950, 0.000000000),
];

// Regularized DCI fit in limited range on flat tiles and one R5 C frame.
#[rustfmt::skip]
const DCI_OUTPUT: [Vector3; 16] = [
    Vector3::new(0.009232904, 0.008155155, 0.003083257),
    Vector3::new(-0.008111385, 0.018147452, -0.017905798),
    Vector3::new(-0.003996296, 0.006126675, -0.005446185),
    Vector3::new(-0.003929446, 0.000244571, -0.023002879),
    Vector3::new(0.008042184, -0.010840429, -0.004309001),
    Vector3::new(-0.007705699, 0.000041679, 0.002010779),
    Vector3::new(0.002883807, 0.005906155, -0.016624884),
    Vector3::new(-0.005063454, -0.000413581, 0.003143440),
    Vector3::new(-0.000409882, -0.000053840, 0.007860572),
    Vector3::new(-0.053588193, 0.010778411, 0.000689409),
    Vector3::new(0.019943654, -0.032086048, 0.052281261),
    Vector3::new(0.018927276, -0.003181568, 0.044317230),
    Vector3::new(-0.043171467, 0.065565365, -0.059278834),
    Vector3::new(0.024256577, 0.006774883, -0.049796209),
    Vector3::new(0.054847803, -0.041501680, 0.000898309),
    Vector3::new(-0.049981351, -0.013558924, 0.018050946),
];

#[rustfmt::skip]
const DCI_GAMUT: [Vector3; 7] = [
    Vector3::new(0.473223620, -0.153094041, 0.149109130),
    Vector3::new(-0.322942076, -1.465521973, 0.467609140),
    Vector3::new(0.159368435, -0.733532677, 0.180406370),
    Vector3::new(-0.008243612, -0.080638811, 0.002409567),
    Vector3::new(-0.002841799, 0.001345427, -0.006615742),
    Vector3::new(0.010950362, 0.010487993, 0.002637868),
    Vector3::new(0.209750342, -0.535085687, -0.170593090),
];

// Chroma fit of one R5 C frame and synthetic coloured tiles.
#[rustfmt::skip]
const CANON709_OUTPUT: [Vector3; 16] = [
    Vector3::new(-0.020115795, 0.007884497, 0.004124489),
    Vector3::new(0.020409338, 0.006330813, -0.037849793),
    Vector3::new(-0.006580121, 0.007009227, 0.001675989),
    Vector3::new(0.019030754, -0.003107165, -0.014990837),
    Vector3::new(-0.070123160, -0.007143531, -0.019643263),
    Vector3::new(-0.005197241, 0.001984166, 0.035277999),
    Vector3::new(0.027811730, -0.023105447, -0.022363924),
    Vector3::new(-0.051585441, 0.005400120, -0.007439816),
    Vector3::new(0.036857870, 0.006498699, 0.009419200),
    Vector3::new(-0.013685616, 0.006832892, 0.004092499),
    Vector3::new(0.132119182, -0.041178878, 0.075860796),
    Vector3::new(0.008652998, 0.004466085, 0.022406292),
    Vector3::new(-0.324912303, 0.045729283, -0.119025674),
    Vector3::new(0.133012501, -0.003850721, -0.003134583),
    Vector3::new(0.032966394, -0.011310092, -0.026799862),
    Vector3::new(-0.013772836, 0.028604297, 0.042596997),
];

#[rustfmt::skip]
const CANON709_GAMUT: [Vector3; 5] = [
    Vector3::new(0.924854132, 0.487428639, 0.836152561),
    Vector3::new(-0.827472039, -1.012585823, -0.594111205),
    Vector3::new(0.162403493, 0.398899583, 0.019530584),
    Vector3::new(0.005223460, 0.030051100, -0.032660678),
    Vector3::new(-0.005715238, 0.010055887, -0.002591549),
];

/// `output` and the result are (red, green, blue) codes.
pub(crate) fn refine_wide_dr(color_space: RawColorSpace, scene: Vector3, output: (u16, u16, u16)) -> (u16, u16, u16) {
    if scene.x == scene.y && scene.y == scene.z {
        return output;
    }

    let bt709 = color_space == RawColorSpace::Bt709;
    adjust_chroma(
        encode_log2(scene),
        output,
        output,
        if bt709 { &BT709_LOG2 } else { &BT2020_LOG2 },
        if bt709 { &BT709_OUTPUT } else { &BT2020_OUTPUT },
    )
}

pub(crate) fn pack_wide_dr_video_level(full_range: u16) -> u16 {
    to_u16((VIDEO_BLACK + VIDEO_SPAN * f64::from(full_range) / f64::from(u16::MAX) + 0.5).floor())
}

/// `output` and the result are (red, green, blue) codes.
pub(crate) fn refine_cmt709(scene: Vector3, output: (u16, u16, u16)) -> (u16, u16, u16) {
    let log2 = encode_log2(scene);
    let tone = (
        adjust(output.0, tone_residual(log2.x, &CMT709_TONE), f64::from(u16::MAX)),
        adjust(output.1, tone_residual(log2.y, &CMT709_TONE), f64::from(u16::MAX)),
        adjust(output.2, tone_residual(log2.z, &CMT709_TONE), f64::from(u16::MAX)),
    );
    if scene.x == scene.y && scene.y == scene.z {
        tone
    } else {
        adjust_chroma(log2, output, tone, &CMT709_LOG2, &CMT709_OUTPUT)
    }
}

/// `output` and the result are (red, green, blue) codes.
pub(crate) fn refine_canon709(
    output: (u16, u16, u16),
    uncompressed: Vector3,
    softened: Vector3,
    linear_luma: f64,
    linear_span: f64,
    weights: Vector3,
) -> (u16, u16, u16) {
    let display = display_unit(output);
    let chroma = evaluate(display, &CANON709_OUTPUT, BT709_LUMA);
    let mean = weights.x * display.x + weights.y * display.y + weights.z * display.z;
    let fade = clamp(1.0 - (mean - 0.38).abs() / 0.53, 0.0, 1.0);
    let light = clamp(mean - 0.25, -0.3, 0.65);
    let spread = min(3.0, linear_span / max(linear_luma, 0.02));
    let contrast = Vector3::new(display.x - mean, display.y - mean, display.z - mean);
    let gamut_delta = Vector3::new(
        uncompressed.x - display.x,
        uncompressed.y - display.y,
        uncompressed.z - display.z,
    );
    let softened_delta = Vector3::new(softened.x - display.x, softened.y - display.y, softened.z - display.z);
    let density = spread * light;
    let terms = [
        gamut_delta,
        scale(gamut_delta, fade),
        softened_delta,
        scale(contrast, fade * spread),
        Vector3::new(density, density, density),
    ];
    let residual = add_channel_residual(chroma, &CANON709_GAMUT, &terms);
    (
        adjust(output.0, residual.x, f64::from(u16::MAX)),
        adjust(output.1, residual.y, f64::from(u16::MAX)),
        adjust(output.2, residual.z, f64::from(u16::MAX)),
    )
}

// DCI is interpolated in video range, then expanded by the shared sampler.
pub(crate) fn encode_limited_dci(scene: f64) -> u16 {
    to_u16(clamp(
        VIDEO_BLACK + VIDEO_SPAN * raw_transfer::encode_signed_dci(scene) + 0.5,
        0.0,
        f64::from(u16::MAX),
    ))
}

pub(crate) fn decode_limited_dci(code: u16) -> f64 {
    raw_transfer::decode_signed_dci((f64::from(code) - VIDEO_BLACK) / VIDEO_SPAN)
}

/// The result is (red, green, blue) codes.
pub(crate) fn refine_dci(rgb: Vector3, compressed: Vector3, luma: f64, weights: Vector3) -> (u16, u16, u16) {
    let (red, green, blue) = (
        encode_limited_dci(compressed.x),
        encode_limited_dci(compressed.y),
        encode_limited_dci(compressed.z),
    );
    let display = Vector3::new(
        (f64::from(red) - VIDEO_BLACK) / VIDEO_SPAN,
        (f64::from(green) - VIDEO_BLACK) / VIDEO_SPAN,
        (f64::from(blue) - VIDEO_BLACK) / VIDEO_SPAN,
    );
    let chroma = evaluate(display, &DCI_OUTPUT, weights);

    // The additional terms use the distance from neutral and the change
    // between several generated gamut treatments in the DCI signal domain.
    let uncompressed = Vector3::new(
        f64::from(i32::from(encode_limited_dci(rgb.x)) - i32::from(red)) / VIDEO_SPAN,
        f64::from(i32::from(encode_limited_dci(rgb.y)) - i32::from(green)) / VIDEO_SPAN,
        f64::from(i32::from(encode_limited_dci(rgb.z)) - i32::from(blue)) / VIDEO_SPAN,
    );
    let tone = raw_transfer::encode_signed_dci(min(16.0, luma));
    let fade = clamp(1.0 - (tone - 0.35).abs() / 0.55, 0.0, 1.0);
    let skew = clamp(tone - 0.25, -0.3, 0.7);
    let span = max(rgb.x, max(rgb.y, rgb.z)) - min(rgb.x, min(rgb.y, rgb.z));
    let spread = min(3.0, span / max(luma, 0.02));
    let mean = weights.x * display.x + weights.y * display.y + weights.z * display.z;
    let contrast = Vector3::new(display.x - mean, display.y - mean, display.z - mean);
    let desaturation = |channel: f64| -> f64 {
        clamp(
            raw_transfer::encode_signed_dci(luma + (channel - luma) * 0.8) - raw_transfer::encode_signed_dci(channel),
            -0.7,
            0.7,
        )
    };
    let desaturation = Vector3::new(desaturation(rgb.x), desaturation(rgb.y), desaturation(rgb.z));
    let terms = [
        uncompressed,
        scale(uncompressed, tone),
        scale(desaturation, fade),
        scale(contrast, spread),
        Vector3::new(spread * fade, spread * fade, spread * fade),
        Vector3::new(spread * skew, spread * skew, spread * skew),
        scale(contrast, skew),
    ];

    let residual = add_channel_residual(chroma, &DCI_GAMUT, &terms);
    (
        adjust(red, residual.x, VIDEO_SPAN),
        adjust(green, residual.y, VIDEO_SPAN),
        adjust(blue, residual.z, VIDEO_SPAN),
    )
}

fn scale(vector: Vector3, factor: f64) -> Vector3 {
    Vector3::new(vector.x * factor, vector.y * factor, vector.z * factor)
}

fn display_unit(code: (u16, u16, u16)) -> Vector3 {
    const TO_UNIT: f64 = 1.0 / (u16::MAX as f64);
    Vector3::new(
        f64::from(code.0) * TO_UNIT,
        f64::from(code.1) * TO_UNIT,
        f64::from(code.2) * TO_UNIT,
    )
}

fn encode_log2(scene: Vector3) -> Vector3 {
    Vector3::new(
        log_curves::encode(LogCurve::CanonLog2, 0.9 * scene.x),
        log_curves::encode(LogCurve::CanonLog2, 0.9 * scene.y),
        log_curves::encode(LogCurve::CanonLog2, 0.9 * scene.z),
    )
}

fn adjust_chroma(
    log2: Vector3,
    unadjusted: (u16, u16, u16),
    output: (u16, u16, u16),
    log2_coefficients: &[Vector3],
    display_coefficients: &[Vector3],
) -> (u16, u16, u16) {
    let display = display_unit(unadjusted);
    let input_residual = evaluate(log2, log2_coefficients, BT709_LUMA);
    let output_residual = evaluate(display, display_coefficients, BT709_LUMA);
    (
        adjust(output.0, input_residual.x + output_residual.x, f64::from(u16::MAX)),
        adjust(output.1, input_residual.y + output_residual.y, f64::from(u16::MAX)),
        adjust(output.2, input_residual.z + output_residual.z, f64::from(u16::MAX)),
    )
}

/// `knots` are (code, residual) pairs.
fn tone_residual(code: f64, knots: &[(f64, f64)]) -> f64 {
    for i in 1..knots.len() {
        let (position, residual) = knots[i];
        if code <= position {
            let (start, start_residual) = knots[i - 1];
            return start_residual + (residual - start_residual) * (code - start) / (position - start);
        }
    }

    0.0
}

fn add_channel_residual(result: Vector3, coefficients: &[Vector3], terms: &[Vector3]) -> Vector3 {
    let mut red = result.x;
    let mut green = result.y;
    let mut blue = result.z;
    for i in 0..coefficients.len() {
        red += coefficients[i].x * terms[i].x;
        green += coefficients[i].y * terms[i].y;
        blue += coefficients[i].z * terms[i].z;
    }

    Vector3::new(red, green, blue)
}

fn evaluate(color: Vector3, coefficients: &[Vector3], weights: Vector3) -> Vector3 {
    let rg = 2.0 * (color.x - color.y);
    let bg = 2.0 * (color.z - color.y);
    if coefficients.len() == 2 {
        return sum(coefficients, &[bg, rg]);
    }

    // Group cubic chroma terms by their code-space lighting coordinate.
    let luma = 2.0 * (weights.x * color.x + weights.y * color.y + weights.z * color.z) - 1.0;
    let luma_quadratic = 0.5 * (3.0 * luma * luma - 1.0);
    let bg_squared = bg * bg;
    let rg_squared = rg * rg;
    let mixed = rg * bg;
    sum(
        coefficients,
        &[
            bg,
            bg_squared,
            bg_squared * bg,
            rg,
            mixed,
            rg * bg_squared,
            rg_squared,
            rg_squared * bg,
            rg_squared * rg,
            luma * bg,
            luma * bg_squared,
            luma * rg,
            luma * mixed,
            luma * rg_squared,
            luma_quadratic * bg,
            luma_quadratic * rg,
        ],
    )
}

fn sum(coefficients: &[Vector3], terms: &[f64]) -> Vector3 {
    let mut red = 0.0;
    let mut green = 0.0;
    let mut blue = 0.0;
    for index in 0..coefficients.len() {
        let coefficient = coefficients[index];
        let term = terms[index];
        red += coefficient.x * term;
        green += coefficient.y * term;
        blue += coefficient.z * term;
    }

    Vector3::new(red, green, blue)
}

/// `scale` is `ushort.MaxValue` in the C# default.
fn adjust(code: u16, residual: f64, scale: f64) -> u16 {
    to_u16(clamp(
        (f64::from(code) + scale * residual).round_ties_even(),
        0.0,
        f64::from(u16::MAX),
    ))
}

/// Compare against .NET reference inputs and results stored as bit patterns.
#[cfg(test)]
pub(super) mod oracle_tests {

    use super::*;

    /// One line of an oracle file: hexadecimal numbers separated by spaces.
    pub(crate) struct Case {
        tokens: Vec<u64>,
        next: usize,
    }

    impl Case {
        fn token(&mut self) -> u64 {
            let token = self.tokens[self.next];
            self.next += 1;
            token
        }

        /// A double, written as its bit pattern.
        pub(crate) fn f(&mut self) -> f64 {
            f64::from_bits(self.token())
        }

        pub(crate) fn v(&mut self) -> Vector3 {
            let x = self.f();
            let y = self.f();
            let z = self.f();
            Vector3::new(x, y, z)
        }

        /// A 16-bit code.
        pub(crate) fn c(&mut self) -> u16 {
            u16::try_from(self.token()).unwrap()
        }

        pub(crate) fn t(&mut self) -> (u16, u16, u16) {
            let red = self.c();
            let green = self.c();
            let blue = self.c();
            (red, green, blue)
        }

        pub(crate) fn b(&mut self) -> bool {
            self.token() != 0
        }

        pub(crate) fn i(&mut self) -> usize {
            self.token() as usize
        }

        pub(crate) fn finish(&self) {
            assert_eq!(self.tokens.len(), self.next, "the line has numbers that were not read");
        }
    }

    /// The cases of `<name>.txt`, or `None` (with a printed note) when the oracle has not been run.
    pub(crate) fn read_cases(name: &str) -> Option<Vec<Case>> {
        let path = crate::support::test_support::reference_folder("color-r5c")?.join(format!("{name}.txt"));

        let text = std::fs::read_to_string(path).unwrap();
        Some(
            text.lines()
                .filter(|line| !line.is_empty())
                .map(|line| Case {
                    tokens: line
                        .split(' ')
                        .map(|token| u64::from_str_radix(token, 16).unwrap())
                        .collect(),
                    next: 0,
                })
                .collect(),
        )
    }

    /// Bit for bit, except that every not-a-number equals every other (.NET's `double.NaN` has
    /// the sign bit set, Rust's `f64::NAN` has not).
    pub(crate) fn same(expected: f64, actual: f64) -> bool {
        expected.to_bits() == actual.to_bits() || (expected.is_nan() && actual.is_nan())
    }

    pub(crate) fn same_vector(expected: Vector3, actual: Vector3) -> bool {
        same(expected.x, actual.x) && same(expected.y, actual.y) && same(expected.z, actual.z)
    }

    /// Counts the cases and the ones that differ, and fails at the end when any did.
    pub(crate) struct Tally {
        name: &'static str,
        cases: usize,
        different: usize,
    }

    impl Tally {
        pub(crate) fn new(name: &'static str) -> Tally {
            Tally {
                name,
                cases: 0,
                different: 0,
            }
        }

        pub(crate) fn add(&mut self, identical: bool, describe: impl FnOnce() -> String) {
            self.cases += 1;
            if !identical {
                self.different += 1;
                if self.different <= 5 {
                    println!("{}: case {} differs: {}", self.name, self.cases - 1, describe());
                }
            }
        }

        pub(crate) fn finish(self) {
            println!(
                "{}: {} cases compared, {} differ",
                self.name, self.cases, self.different
            );
            assert_eq!(0, self.different, "{}", self.name);
            assert!(self.cases > 0, "{}", self.name);
        }
    }

    #[test]
    fn refine_wide_dr_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_refine_wide_dr") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::refine_wide_dr");
        for mut case in cases {
            let color_space = if case.i() == 0 {
                RawColorSpace::Bt709
            } else {
                RawColorSpace::Bt2020
            };
            let (scene, output, expected) = (case.v(), case.t(), case.t());
            case.finish();
            let actual = refine_wide_dr(color_space, scene, output);
            tally.add(expected == actual, || {
                format!("{scene:?} {output:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn refine_cmt709_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_refine_cmt709") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::refine_cmt709");
        for mut case in cases {
            let (scene, output, expected) = (case.v(), case.t(), case.t());
            case.finish();
            let actual = refine_cmt709(scene, output);
            tally.add(expected == actual, || {
                format!("{scene:?} {output:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn refine_canon709_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_refine_canon709") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::refine_canon709");
        for mut case in cases {
            let (output, uncompressed, softened) = (case.t(), case.v(), case.v());
            let (linear_luma, linear_span, weights, expected) = (case.f(), case.f(), case.v(), case.t());
            case.finish();
            let actual = refine_canon709(output, uncompressed, softened, linear_luma, linear_span, weights);
            tally.add(expected == actual, || {
                format!("{output:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn pack_wide_dr_video_level_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_pack_wide_dr_video_level") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::pack_wide_dr_video_level");
        for mut case in cases {
            let (code, expected) = (case.c(), case.c());
            case.finish();
            let actual = pack_wide_dr_video_level(code);
            tally.add(expected == actual, || format!("{code}: {expected} against {actual}"));
        }
        tally.finish();
    }

    #[test]
    fn encode_limited_dci_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_encode_limited_dci") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::encode_limited_dci");
        for mut case in cases {
            let (scene, expected) = (case.f(), case.c());
            case.finish();
            let actual = encode_limited_dci(scene);
            tally.add(expected == actual, || format!("{scene}: {expected} against {actual}"));
        }
        tally.finish();
    }

    #[test]
    fn decode_limited_dci_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_decode_limited_dci") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::decode_limited_dci");
        for mut case in cases {
            let (code, expected) = (case.c(), case.f());
            case.finish();
            let actual = decode_limited_dci(code);
            tally.add(same(expected, actual), || {
                format!("{code}: {expected:e} against {actual:e}")
            });
        }
        tally.finish();
    }

    #[test]
    fn refine_dci_matches_the_oracle() {
        let Some(cases) = read_cases("output_color_refine_dci") else {
            return;
        };
        let mut tally = Tally::new("r5c_output_color::refine_dci");
        for mut case in cases {
            let (rgb, compressed, luma, weights, expected) = (case.v(), case.v(), case.f(), case.v(), case.t());
            case.finish();
            let actual = refine_dci(rgb, compressed, luma, weights);
            tally.add(expected == actual, || {
                format!("{rgb:?} {compressed:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }
}
