//! Port of src/DoubleFish.Core/Color/HdrViewAssistLutGenerator.cs.
//!
//! Generates an SDR preview look from normalized, range-expanded BT.2020 PQ or HLG RGB. The
//! compact response curves were fitted to independent neutral and chroma charts. The generated
//! cube approximates the observed display look using the published BT.2020 and BT.709 primaries.

use super::cube_lut::{argument_out_of_range_with_value, CubeLut};
use super::matrix3x3::Vector3;
use super::rgb_color_space::RgbColorSpace;
use super::Result;
use crate::api::BuiltInColorTransform;
use crate::support::dotnet_math;

const SIGNAL_INTERVALS: i32 = 1023;
const LINEAR_INTERVALS: i32 = 16383;
const PEAK_OUTPUT: f64 = 1021.0 / SIGNAL_INTERVALS as f64;

struct Profile {
    black: i32,
    white: i32,
    decoder_coefficients: &'static [f64],
    tone_coefficients: &'static [f64],
}

// These are fitted spline coefficients. The decoder coefficients use a uniform cubic B-spline;
// the tone coefficients use the truncated-power cubic basis and return 10-bit display units.
// The digits are those of the C# source: some are more than a double holds.
#[allow(clippy::excessive_precision)]
static PQ: Profile = Profile {
    black: 64,
    white: 784,
    decoder_coefficients: &[
        -0.000417783756807, 0.000125629800031, -0.000084659026173, 0.000029471434736,
        0.000624008162131, 0.001145225769714, 0.001775596397106, 0.002692368962095,
        0.004003311232951, 0.005844318996762, 0.008438415390314, 0.012002092298794,
        0.016964173883917, 0.023701403548403, 0.032942131696143, 0.045470595101150,
        0.062510519772986, 0.085533388122053, 0.116669706199842, 0.158795186926689,
        0.215624698358761, 0.292749166501961, 0.396893310505167, 0.538593968508909,
        0.729897928711906, 0.999580029562885, 1.271781876721298,
    ],
    tone_coefficients: &[
        1.209361173, 512.744928582, -1537.461710866, 8569.855321356,
        -1212.203342560, -8509.954646410, 1668.973929799, 608.200661105,
        -1038.604822600, -309.164900006, -18310.620328724, 24986.592111506,
        -8886.842811519, 2289.532484065, -1002.403885670, 2087.526526743,
        2358.418966803, 350.522063164,
    ],
};

#[allow(clippy::excessive_precision)]
static HLG: Profile = Profile {
    black: 75,
    white: 962,
    decoder_coefficients: &[
        -0.000080656902219, 0.000017326807110, 0.000011394420065, -0.000040347538996,
        0.000587924775114, 0.002013865274500, 0.004112006028282, 0.007002688635940,
        0.010583562347541, 0.014933576796709, 0.019988242668211, 0.025792151403741,
        0.032314462461630, 0.039635512424251, 0.047483004646309, 0.057746007705138,
        0.070945808030089, 0.088073007655354, 0.110050514886342, 0.138715206044429,
        0.175160238998108, 0.223648801664545, 0.282973482078541, 0.369806190717924,
        0.555663849294612, 0.986785947164792, 1.497192316472811,
    ],
    tone_coefficients: &[
        1.288295371, 148.739414329, 7735.641153807, -14195.703851148,
        -11544.000259932, 27542.630112920, -5448.648854786, 6291.577124210,
        -7999.489341516, 4457.322148211, 11583.172660480, -15234.580319773,
        4601.602566659, -1306.501021632, -1938.991075707, 10524.318270929,
        7841.513185968, -59457.418977447,
    ],
};

/// Generates the display assist for [`BuiltInColorTransform::Bt2020PqToRec709`] or
/// [`BuiltInColorTransform::Bt2020HlgToRec709`].
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] for another transform, or for a size a [`CubeLut`] cannot have.
pub(crate) fn generate(transform: BuiltInColorTransform, size: i32) -> Result<CubeLut> {
    let (profile, title) = get_profile(transform)?;
    let mut cube = CubeLut::new(size, Some(title))?;
    let to_bt709 = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::BT2020, &RgbColorSpace::BT709);
    let decode = build_decoder(profile);
    let encode = build_encoder(profile, &decode);
    let grid: Vec<f64> = (0..size).map(|i| sample(&decode, f64::from(i) / f64::from(size - 1))).collect();

    let mut index = 0;
    for blue in &grid {
        for green in &grid {
            for red in &grid {
                let rgb = to_bt709.transform(Vector3::new(*red, *green, *blue));
                cube.set_entry_at(
                    index,
                    Vector3::new(sample(&encode, rgb.x), sample(&encode, rgb.y), sample(&encode, rgb.z)),
                );
                index += 1;
            }
        }
    }

    Ok(cube)
}

fn get_profile(transform: BuiltInColorTransform) -> Result<(&'static Profile, &'static str)> {
    match transform {
        BuiltInColorTransform::Bt2020PqToRec709 => Ok((&PQ, "DoubleFish BT.2020 PQ to Rec.709")),
        BuiltInColorTransform::Bt2020HlgToRec709 => Ok((&HLG, "DoubleFish BT.2020 HLG to Rec.709")),
        _ => Err(argument_out_of_range_with_value(
            "transform",
            &format_args!("{transform:?}"),
            "Expected a BT.2020 HDR transform.",
        )),
    }
}

fn build_decoder(profile: &Profile) -> Vec<f64> {
    let white = profile.white as usize;
    let mut values = vec![0.0; SIGNAL_INTERVALS as usize + 1];
    let black = evaluate_decoder(profile.decoder_coefficients, 0.0);
    for i in 1..=white {
        let input = i as f64 / f64::from(profile.white);
        let decoded = evaluate_decoder(profile.decoder_coefficients, input) - black;
        values[i] = dotnet_math::max(values[i - 1], decoded);
    }

    let white_value = values[white];
    for value in &mut values[1..white] {
        *value /= white_value;
    }
    values[white..].fill(1.0);
    values
}

fn build_encoder(profile: &Profile, decoder: &[f64]) -> Vec<f64> {
    let mut values = vec![0.0; LINEAR_INTERVALS as usize + 1];
    let mut tone = vec![0.0; profile.white as usize + 1];
    for i in profile.black + 1..profile.white {
        let signal = f64::from(i - profile.black) / f64::from(profile.white - profile.black);
        tone[i as usize] = dotnet_math::clamp(
            evaluate_tone(profile.tone_coefficients, signal) / f64::from(SIGNAL_INTERVALS),
            0.0,
            PEAK_OUTPUT,
        );
    }
    tone[profile.white as usize] = PEAK_OUTPUT;

    let mut upper = 1;
    for (i, value) in values.iter_mut().enumerate().take(LINEAR_INTERVALS as usize).skip(1) {
        let linear = i as f64 / f64::from(LINEAR_INTERVALS);
        while decoder[upper] <= linear {
            upper += 1;
        }
        let fraction = (linear - decoder[upper - 1]) / (decoder[upper] - decoder[upper - 1]);
        *value = tone[upper - 1] + (tone[upper] - tone[upper - 1]) * fraction;
    }
    values[LINEAR_INTERVALS as usize] = PEAK_OUTPUT;
    values
}

fn evaluate_decoder(coefficients: &[f64], signal: f64) -> f64 {
    let position = signal * (coefficients.len() - 3) as f64;
    let mut result = 0.0;
    for (i, coefficient) in coefficients.iter().enumerate() {
        let distance = (position - (i as f64 - 1.0)).abs();
        let weight = if distance < 1.0 {
            (4.0 - 6.0 * distance * distance + 3.0 * cube(distance)) / 6.0
        } else if distance < 2.0 {
            cube(2.0 - distance) / 6.0
        } else {
            0.0
        };
        result += coefficient * weight;
    }
    result
}

fn evaluate_tone(coefficients: &[f64], signal: f64) -> f64 {
    let mut result =
        ((coefficients[3] * signal + coefficients[2]) * signal + coefficients[1]) * signal + coefficients[0];
    for (i, coefficient) in coefficients.iter().enumerate().skip(4) {
        let knot = (i - 3) as f64 / (coefficients.len() - 3) as f64;
        result += coefficient * cube(dotnet_math::max(signal - knot, 0.0));
    }
    result
}

fn sample(table: &[f64], input: f64) -> f64 {
    let last = table.len() as i32 - 1;
    let position = dotnet_math::clamp(input, 0.0, 1.0) * f64::from(last);
    let index = (position as i32).min(last - 1);
    let lower = index as usize;
    table[lower] + (table[lower + 1] - table[lower]) * (position - f64::from(index))
}

fn cube(value: f64) -> f64 {
    value * value * value
}
