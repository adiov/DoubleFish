//! Port of src/DoubleFish.Core/Color/Log3ViewAssistLutGenerator.cs.
//!
//! Generates the SDR display look for full-range Canon Log 3 recorded by the EOS R5 C in MP4.
//! The shared tone curve was fitted on generated neutral charts. The log transfer and primaries
//! use their published definitions.

use super::cube_lut::CubeLut;
use super::log_curves::{self, LogCurve};
use super::matrix3x3::Vector3;
use super::rgb_color_space::RgbColorSpace;
use super::Result;
use crate::support::{cmath, dotnet_math};

const DISPLAY_INTERVALS: i32 = 4095;
const LINEAR_INTERVALS: i32 = 16_383;
const LINEAR_UNITS_PER_WHITE: f64 = 749.9;
const WHITE: f64 = 8.655626065330344;

// Truncated-power cubic spline on log2(1 + linear / 0.005).
const TONE_KNOTS: [f64; 14] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.6];
const TONE_COEFFICIENTS: [f64; 18] = [
    19.670800670, -101.129765113, 404.187000601, -260.027883004,
    263.758980693, 20.444782411, -14.366321807, -39.401264980,
    51.356131434, -23.733301271, 16.708342888, -60.546664275,
    47.337262452, -6.153982973, 0.472096151, 14.284042304,
    18.835789731, -36.907630046,
];

/// The look for a recording in Cinema Gamut (`Generate(int size)`).
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] for a size a [`CubeLut`] cannot have.
pub(crate) fn generate(size: i32) -> Result<CubeLut> {
    generate_for_gamut(size, &RgbColorSpace::CINEMA_GAMUT)
}

/// The look for a recording in the given gamut (`Generate(int size, RgbColorSpace gamut)`).
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] for a size a [`CubeLut`] cannot have.
pub(crate) fn generate_for_gamut(size: i32, gamut: &RgbColorSpace) -> Result<CubeLut> {
    let mut cube = CubeLut::new(size, Some(&format!("DoubleFish C-Log 3 {} display assist", gamut.name)))?;
    let to_bt709 = RgbColorSpace::create_conversion_matrix(gamut, &RgbColorSpace::BT709);
    let tone = build_tone_curve();
    let grid: Vec<f64> = (0..size)
        .map(|i| decode_signal(f64::from(i) / f64::from(size - 1) * (4092.0 / f64::from(DISPLAY_INTERVALS))))
        .collect();

    let mut index = 0;
    for blue in &grid {
        for green in &grid {
            for red in &grid {
                let linear = to_bt709.transform(Vector3::new(*red, *green, *blue));
                cube.set_entry_at(
                    index,
                    Vector3::new(sample(&tone, linear.x), sample(&tone, linear.y), sample(&tone, linear.z)),
                );
                index += 1;
            }
        }
    }

    Ok(cube)
}

fn decode_signal(signal: f64) -> f64 {
    dotnet_math::max(0.0, log_curves::decode(LogCurve::CanonLog3, signal) / 0.9) * LINEAR_UNITS_PER_WHITE
}

fn build_tone_curve() -> Vec<f64> {
    let mut tone = vec![0.0; LINEAR_INTERVALS as usize + 1];
    let white = (WHITE * LINEAR_UNITS_PER_WHITE).ceil() as i32;
    for code in 1..white {
        let exposure = cmath::log2(1.0 + f64::from(code) / (LINEAR_UNITS_PER_WHITE * 0.005));
        let mut value = ((TONE_COEFFICIENTS[3] * exposure + TONE_COEFFICIENTS[2]) * exposure + TONE_COEFFICIENTS[1])
            * exposure
            + TONE_COEFFICIENTS[0];
        for (i, knot) in TONE_KNOTS.iter().enumerate() {
            let t = dotnet_math::max(0.0, exposure - knot);
            value += TONE_COEFFICIENTS[i + 4] * t * t * t;
        }
        let code = code as usize;
        tone[code] = dotnet_math::clamp(value / f64::from(DISPLAY_INTERVALS), tone[code - 1], 1.0);
    }
    tone[white as usize..].fill(1.0);
    tone
}

fn sample(tone: &[f64], code: f64) -> f64 {
    let position = dotnet_math::clamp(code, 0.0, f64::from(LINEAR_INTERVALS - 1));
    let lower = position as i32;
    let index = lower as usize;
    tone[index] + (tone[index + 1] - tone[index]) * (position - f64::from(lower))
}
