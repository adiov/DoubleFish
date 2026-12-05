//! Port of src/DoubleFish.Core/Color/RawColorDevelopment.cs.
//!
//! Converts packed RGB48LE from the RAW decoder (linear BT.709, camera white balance) into
//! full-range RGB48LE in the chosen output colour space and gamma. The geometry and creative LUT
//! consume these developed samples.
//!
//! The C# refuses to run on a big-endian runtime (`PlatformNotSupportedException`); here the
//! samples are read and written as little-endian bytes on every machine, so that check is gone.

use std::sync::Arc;
use std::sync::OnceLock;

use rayon::prelude::*;

use super::bradford_adaptation;
use super::matrix3x3::{Matrix3x3, Vector3};
use super::numeric::to_u16;
use super::raw_exposure;
use super::raw_profile_lut::RawProfileLut;
use super::raw_transfer;
use super::rgb_color_space::{Chromaticity, RgbColorSpace};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{
    MediaInfo, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, RawWhiteBalanceSample, SettingsProblem,
};
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

/// The multipliers of the three Bayer colours (`RawWhiteBalanceGains`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RawWhiteBalanceGains {
    pub(crate) red: f64,
    pub(crate) green: f64,
    pub(crate) blue: f64,
}

impl RawWhiteBalanceGains {
    pub(crate) const fn new(red: f64, green: f64, blue: f64) -> RawWhiteBalanceGains {
        RawWhiteBalanceGains { red, green, blue }
    }
}

/// What [`RawColorDevelopment::create`], [`RawColorDevelopment::measure_white_balance`] and
/// `raw_white_balance::measure_click` fail with.
// TODO(port): `color::Error` has no case for `InvalidSettingsException` (an Api exception). Until it
// gets one (`Error::Api(crate::api::Error)`, as `calibration::Error` has), these three functions
// return this pair of the two error types.
#[derive(Debug)]
pub(crate) enum DevelopmentError {
    /// `InvalidSettingsException`: `crate::api::Error::InvalidSettings`.
    Api(crate::api::Error),
    /// The exceptions of this module.
    Color(Error),
}

impl std::fmt::Display for DevelopmentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DevelopmentError::Api(error) => error.fmt(formatter),
            DevelopmentError::Color(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for DevelopmentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DevelopmentError::Api(error) => Some(error),
            DevelopmentError::Color(error) => Some(error),
        }
    }
}

impl From<Error> for DevelopmentError {
    fn from(error: Error) -> DevelopmentError {
        DevelopmentError::Color(error)
    }
}

impl From<crate::api::Error> for DevelopmentError {
    fn from(error: crate::api::Error) -> DevelopmentError {
        DevelopmentError::Api(error)
    }
}

const CHANNELS: usize = 3;
const TRANSFER_STEPS: usize = 65536;
const TRANSFER_MIN: f64 = -0.25;
const TRANSFER_MAX: f64 = 4.0;
const TRANSFER_SCALE: f64 = TRANSFER_STEPS as f64 / (TRANSFER_MAX - TRANSFER_MIN);
const NEUTRAL_TEMPERATURE_KELVIN: i32 = 6500;

const DCI_P3: RgbColorSpace = RgbColorSpace {
    name: "DCI-P3",
    red: Chromaticity::new(0.680, 0.320),
    green: Chromaticity::new(0.265, 0.690),
    blue: Chromaticity::new(0.150, 0.060),
    white: Chromaticity::new(0.314, 0.351),
};

fn canon_log2_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::CanonLog2, true, false))
}

fn canon_log3_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::CanonLog3, true, false))
}

fn bt709_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::Bt709, true, false))
}

fn bt709_video_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::Bt709, false, false))
}

fn dci_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::Dci, true, false))
}

fn dci_stretched_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::Dci, true, true))
}

fn wide_dr_transfer() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| create_transfer_table(RawGamma::WideDr, true, false))
}

/// The colour development of one clip: the matrix, the transfer table and, for the gammas that
/// need one, the output table.
pub(crate) struct RawColorDevelopment {
    rgb_matrix: Matrix3x3,
    gamma: RawGamma,
    stretch_bt709: bool,
    stretch_dci: bool,
    transfer: &'static [f64],
    output_lut: Option<Arc<RawProfileLut>>,
}

impl RawColorDevelopment {
    fn new(
        rgb_matrix: Matrix3x3,
        gamma: RawGamma,
        output_lut: Option<Arc<RawProfileLut>>,
        stretch_bt709: bool,
        stretch_dci: bool,
    ) -> Result<RawColorDevelopment> {
        let transfer = match gamma {
            RawGamma::CanonLog2 => canon_log2_transfer(),
            RawGamma::CanonLog3 => canon_log3_transfer(),
            RawGamma::Bt709 | RawGamma::Bt2020 => {
                if stretch_bt709 {
                    bt709_transfer()
                } else {
                    bt709_video_transfer()
                }
            }
            RawGamma::Dci => {
                if stretch_dci {
                    dci_stretched_transfer()
                } else {
                    dci_transfer()
                }
            }
            RawGamma::WideDr => wide_dr_transfer(),
            _ => return Err(Error::argument_out_of_range("gamma")),
        };
        Ok(RawColorDevelopment {
            rgb_matrix,
            gamma,
            stretch_bt709,
            stretch_dci,
            transfer,
            output_lut,
        })
    }

    /// C# defaults: `click_white_balance` and `use_v2` are null.
    ///
    /// # Errors
    /// `DevelopmentError::Api` with `InvalidSettings` when the settings have errors or ask for
    /// something this developer cannot do.
    pub(crate) fn create(
        settings: &RawDevelopmentSettings,
        shooting_iso: Option<i32>,
        shooting_color_temperature: Option<i32>,
        click_white_balance: Option<RawWhiteBalanceGains>,
        use_v2: Option<bool>,
    ) -> std::result::Result<RawColorDevelopment, DevelopmentError> {
        let problems: Vec<SettingsProblem> = settings
            .validate()
            .into_iter()
            .chain(get_unsupported_settings(settings, shooting_iso, click_white_balance.is_some()))
            .filter(SettingsProblem::is_error)
            .collect();
        if !problems.is_empty() {
            return Err(crate::api::Error::invalid_settings(problems).into());
        }

        let input = RgbColorSpace::BT709;
        let mut output = match settings.color_space {
            RawColorSpace::CinemaGamut => RgbColorSpace::CINEMA_GAMUT,
            RawColorSpace::Bt709 => RgbColorSpace::BT709,
            RawColorSpace::Bt2020 => RgbColorSpace::BT2020,
            RawColorSpace::DciP3 => DCI_P3,
        };
        let mut gamma = settings.gamma;
        let mut output_lut = None;
        if matches!(gamma, RawGamma::Cmt709 | RawGamma::Canon709 | RawGamma::Pq | RawGamma::Hlg)
            || (gamma == RawGamma::WideDr && settings.color_space != RawColorSpace::CinemaGamut)
        {
            output_lut = Some(RawProfileLut::for_output(settings.color_space, gamma)?);
            output = RgbColorSpace::CINEMA_GAMUT;
            gamma = RawGamma::CanonLog2;
        }

        let white_balance = match (settings.white_balance, click_white_balance) {
            (RawWhiteBalanceMode::Custom, _) => create_custom_white_balance(settings, shooting_color_temperature),
            (RawWhiteBalanceMode::Click, Some(gains)) => Matrix3x3::diagonal(gains.red, gains.green, gains.blue),
            _ => Matrix3x3::IDENTITY,
        };

        // The decoded signal already contains the exposure of the shooting ISO.
        let iso_stops = match (settings.iso_speed, shooting_iso) {
            (Some(selected_iso), Some(shooting_iso)) if shooting_iso > 0 => {
                f64::from(raw_exposure::nearest_iso_index(selected_iso) - raw_exposure::nearest_iso_index(shooting_iso)) / 3.0
            }
            _ => 0.0,
        };
        let input_scale = cmath::pow(2.0, settings.brightness_stops + iso_stops) / f64::from(u16::MAX);
        let matrix = RgbColorSpace::create_conversion_matrix(&input, &output)
            .multiply(white_balance)
            .multiply(Matrix3x3::diagonal(input_scale, input_scale, input_scale));
        let cinema_gamut_v2 = settings.color_space == RawColorSpace::CinemaGamut && use_v2 == Some(true);
        Ok(RawColorDevelopment::new(
            matrix,
            gamma,
            output_lut,
            !cinema_gamut_v2,
            cinema_gamut_v2,
        )?)
    }

    /// The source's description with the tags of the developed picture.
    pub(crate) fn get_developed_media_info(source: &MediaInfo, settings: &RawDevelopmentSettings) -> MediaInfo {
        let limited_range = settings.color_space == RawColorSpace::Bt709
            && matches!(settings.gamma, RawGamma::Bt709 | RawGamma::WideDr | RawGamma::Cmt709 | RawGamma::Canon709);
        MediaInfo {
            pixel_format: "rgb48le".to_string(),
            bit_depth: 16,
            color_range: Some(if limited_range { "tv" } else { "pc" }.to_string()),
            color_matrix: Some(if settings.color_space == RawColorSpace::Bt2020 { "bt2020nc" } else { "bt709" }.to_string()),
            color_primaries: match settings.color_space {
                RawColorSpace::Bt709 => Some("bt709".to_string()),
                RawColorSpace::Bt2020 => Some("bt2020".to_string()),
                RawColorSpace::DciP3 => Some("smpte431".to_string()),
                RawColorSpace::CinemaGamut => None,
            },
            color_transfer: match settings.gamma {
                RawGamma::Bt709 | RawGamma::Bt2020 | RawGamma::WideDr | RawGamma::Cmt709 | RawGamma::Canon709 => {
                    Some("bt709".to_string())
                }
                RawGamma::Dci => Some("smpte428".to_string()),
                RawGamma::Pq => Some("smpte2084".to_string()),
                RawGamma::Hlg => Some("arib-std-b67".to_string()),
                RawGamma::CanonLog2 | RawGamma::CanonLog3 => None,
            },
            ..source.clone()
        }
    }

    /// Develops a packed RGB48LE frame in place.
    ///
    /// # Panics
    /// When the matrix turns a sample into not-a-number (a white balance gain that is not finite),
    /// where `Math.Sign` throws `ArithmeticException` in the C#.
    pub(crate) fn apply(&self, rgb48: &mut [u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<()> {
        let row_bytes = validate_buffer(rgb48, width, height)?;
        throw_if_cancellation_requested(cancellation_token)?;
        // Every row is developed from its own samples only.
        rgb48.par_chunks_mut(row_bytes).try_for_each(|row| {
            throw_if_cancellation_requested(cancellation_token)?;
            for pixel in row.chunks_exact_mut(CHANNELS * size_of::<u16>()) {
                let developed = self.rgb_matrix.transform(Vector3::new(
                    f64::from(u16::from_le_bytes([pixel[0], pixel[1]])),
                    f64::from(u16::from_le_bytes([pixel[2], pixel[3]])),
                    f64::from(u16::from_le_bytes([pixel[4], pixel[5]])),
                ));
                let red = to_sample(self.encode(developed.x));
                let green = to_sample(self.encode(developed.y));
                let blue = to_sample(self.encode(developed.z));
                let mut samples = [red, green, blue];
                if let Some(output_lut) = &self.output_lut {
                    output_lut.sample(red, green, blue, &mut samples);
                }
                pixel[0..2].copy_from_slice(&samples[0].to_le_bytes());
                pixel[2..4].copy_from_slice(&samples[1].to_le_bytes());
                pixel[4..6].copy_from_slice(&samples[2].to_le_bytes());
            }
            Ok(())
        })
    }

    /// The gains that make the 7 x 7 block around the sample neutral. Samples that are too dark
    /// or clipped do not count.
    ///
    /// # Errors
    /// `DevelopmentError::Api` with `InvalidSettings` when no sample of the block counts.
    pub(crate) fn measure_white_balance(
        rgb48: &[u8],
        width: i32,
        height: i32,
        sample: RawWhiteBalanceSample,
    ) -> std::result::Result<RawWhiteBalanceGains, DevelopmentError> {
        validate_buffer(rgb48, width, height)?;
        if !sample.source_x.is_finite()
            || sample.source_x < 0.0
            || sample.source_x > 1.0
            || !sample.source_y.is_finite()
            || sample.source_y < 0.0
            || sample.source_y > 1.0
        {
            return Err(Error::argument_out_of_range("sample").into());
        }

        const RADIUS: i32 = 3;
        const MIN_INTENSITY: i32 = 64;
        const MAX_INTENSITY: i32 = 65000;
        let x = (width - 1).min((sample.source_x * f64::from(width)) as i32);
        let y = (height - 1).min((sample.source_y * f64::from(height)) as i32);
        let (mut red, mut green, mut blue) = (0_i32, 0_i32, 0_i32);
        for j in 0.max(y - RADIUS)..=(height - 1).min(y + RADIUS) {
            for i in 0.max(x - RADIUS)..=(width - 1).min(x + RADIUS) {
                let offset = (j as usize * width as usize + i as usize) * CHANNELS * size_of::<u16>();
                let r = i32::from(u16::from_le_bytes([rgb48[offset], rgb48[offset + 1]]));
                let g = i32::from(u16::from_le_bytes([rgb48[offset + 2], rgb48[offset + 3]]));
                let b = i32::from(u16::from_le_bytes([rgb48[offset + 4], rgb48[offset + 5]]));
                let usable = |value: i32| value > MIN_INTENSITY && value < MAX_INTENSITY;
                if usable(r) && usable(g) && usable(b) {
                    red += r;
                    green += g;
                    blue += b;
                }
            }
        }

        if green == 0 {
            let problems = vec![SettingsProblem::error(
                "ClickWhiteBalance",
                "The white balance sample is too dark or clipped. Choose an evenly lit neutral area.",
            )];
            return Err(crate::api::Error::invalid_settings(problems).into());
        }

        Ok(RawWhiteBalanceGains::new(f64::from(green) / f64::from(red), 1.0, f64::from(green) / f64::from(blue)))
    }

    fn encode(&self, linear: f64) -> f64 {
        let position = (linear - TRANSFER_MIN) * TRANSFER_SCALE;
        if position >= 0.0 && position < TRANSFER_STEPS as f64 {
            let index = position as i32 as usize;
            self.transfer[index] + (position - index as f64) * (self.transfer[index + 1] - self.transfer[index])
        } else {
            transfer(self.gamma, linear, self.stretch_bt709, self.stretch_dci)
        }
    }

    /// The matrix from the decoder's samples to linear output values (1.0 is 90 % of the transfer's
    /// white). Not in the C# (a private field there): for the comparison with the C#.
    #[cfg(test)]
    pub(crate) fn rgb_matrix(&self) -> Matrix3x3 {
        self.rgb_matrix
    }
}

/// Keeps choices the backend cannot perform as concrete errors rather than silently rendering the
/// same pixels as the neutral defaults.
pub(crate) fn get_unsupported_settings(
    settings: &RawDevelopmentSettings,
    shooting_iso: Option<i32>,
    can_click_white_balance: bool,
) -> Vec<SettingsProblem> {
    let mut problems = Vec::new();
    if settings.correct_chromatic_aberration {
        problems.push(SettingsProblem::error(
            "CorrectChromaticAberration",
            "Lens chromatic aberration correction is unavailable with this RAW decoder.",
        ));
    }
    if settings.correct_peripheral_illumination {
        problems.push(SettingsProblem::error(
            "CorrectPeripheralIllumination",
            "Lens vignetting correction is unavailable with this RAW decoder.",
        ));
    }
    if settings.iso_speed.is_some() && !shooting_iso.is_some_and(|iso| iso > 0) {
        problems.push(SettingsProblem::error("IsoSpeed", "A custom ISO requires the clip's recorded ISO."));
    }
    if settings.white_balance == RawWhiteBalanceMode::Click && !can_click_white_balance {
        problems.push(SettingsProblem::error(
            "ClickWhiteBalance",
            "The white balance sample has not been measured in the selected source frame.",
        ));
    }
    if settings.sharpness_enabled && settings.sharpness_strength > 0 {
        problems.push(SettingsProblem::error("SharpnessStrength", "Detail sharpening is unavailable with this RAW decoder."));
    }
    if settings.noise_reduction > 0 {
        problems.push(SettingsProblem::error("NoiseReduction", "Noise reduction is unavailable with this RAW decoder."));
    }
    problems
}

fn to_sample(code: f64) -> u16 {
    to_u16((dotnet_math::clamp(code, 0.0, 1.0) * f64::from(u16::MAX)).round_ties_even())
}

/// C# defaults: `stretch_bt709` true, `stretch_dci` false.
fn create_transfer_table(gamma: RawGamma, stretch_bt709: bool, stretch_dci: bool) -> Vec<f64> {
    (0..=TRANSFER_STEPS).map(|i| transfer(gamma, TRANSFER_MIN + i as f64 / TRANSFER_SCALE, stretch_bt709, stretch_dci)).collect()
}

/// # Panics
/// For a gamma without a scene transfer (the C# throws `ArgumentOutOfRangeException` from the
/// default arm of its switch); [`RawColorDevelopment::new`] accepts no such gamma.
fn transfer(gamma: RawGamma, linear: f64, stretch_bt709: bool, stretch_dci: bool) -> f64 {
    match gamma {
        RawGamma::CanonLog2 | RawGamma::CanonLog3 | RawGamma::Bt709 | RawGamma::Bt2020 | RawGamma::WideDr | RawGamma::Dci => {
            f64::from(raw_transfer::encode_scene(linear / 0.9, gamma, stretch_bt709, stretch_dci)) / f64::from(u16::MAX)
        }
        _ => panic!("{}", Error::argument_out_of_range("gamma")),
    }
}

fn create_custom_white_balance(settings: &RawDevelopmentSettings, shooting_color_temperature: Option<i32>) -> Matrix3x3 {
    // Compute the relative adjustment in XYZ, because the decoder has already balanced its RGB to
    // the shooting white. In camera terms a higher setting warms the image, so this adapts the
    // selected white to the original one. Approximate the tint axis as a green/magenta gain that
    // preserves the geometric mean of the three RGB gains.
    let source = black_body_chromaticity(settings.color_temperature_kelvin);
    let target = black_body_chromaticity(shooting_color_temperature.unwrap_or(NEUTRAL_TEMPERATURE_KELVIN));
    let temperature = RgbColorSpace::BT709
        .create_xyz_to_rgb_matrix()
        .multiply(bradford_adaptation::create_matrix(source, target))
        .multiply(RgbColorSpace::BT709.create_rgb_to_xyz_matrix());
    let tint = cmath::pow(2.0, settings.white_balance_shift / 12.0);
    let inverse_tint = 1.0 / tint.sqrt();
    Matrix3x3::diagonal(inverse_tint, tint, inverse_tint).multiply(temperature)
}

// Kang et al., "Design of Advanced Color Temperature Control System for HDTV Applications",
// JTIE 49(9), 2002. Fit the Planckian locus from 1667 to 25000 K. Above its fitted range the
// colour changes slowly.
fn black_body_chromaticity(kelvin: i32) -> Chromaticity {
    let k = f64::from(kelvin.clamp(1667, 25000));
    let square = k * k;
    let cube = square * k;
    let x = if k <= 4000.0 {
        -0.2661239e9 / cube - 0.2343580e6 / square + 0.8776956e3 / k + 0.179910
    } else {
        -3.0258469e9 / cube + 2.1070379e6 / square + 0.2226347e3 / k + 0.240390
    };
    let y = if k <= 2222.0 {
        ((-1.1063814 * x - 1.34811020) * x + 2.18555832) * x - 0.20219683
    } else if k <= 4000.0 {
        ((-0.9549476 * x - 1.37418593) * x + 2.09137015) * x - 0.16748867
    } else {
        ((3.0817580 * x - 5.87338670) * x + 3.75112997) * x - 0.37001483
    };
    Chromaticity::new(x, y)
}

/// Returns the bytes of one row.
fn validate_buffer(rgb48: &[u8], width: i32, height: i32) -> Result<usize> {
    Error::throw_if_negative_or_zero(width, "width")?;
    Error::throw_if_negative_or_zero(height, "height")?;
    let row_bytes = width.checked_mul((CHANNELS * size_of::<u16>()) as i32).ok_or(Error::Overflow)?;
    if rgb48.len() as i64 != i64::from(row_bytes) * i64::from(height) {
        return Err(Error::Argument("The RGB48 frame length does not match its dimensions. (Parameter 'rgb48')".to_string()));
    }
    Ok(row_bytes as usize)
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::Expected;
    use crate::color::quick_demosaic::oracle_support::u16_words;

    /// One development of the oracle's `DevelopmentCase`.
    #[derive(Default)]
    struct Case {
        settings: RawDevelopmentSettings,
        shooting_iso: Option<i32>,
        shooting_kelvin: Option<i32>,
        click: Option<RawWhiteBalanceGains>,
        use_v2: Option<bool>,
    }

    fn development_cases() -> Vec<Case> {
        let mut cases = Vec::new();
        let pairs = [
            (RawColorSpace::CinemaGamut, RawGamma::CanonLog2),
            (RawColorSpace::CinemaGamut, RawGamma::CanonLog3),
            (RawColorSpace::CinemaGamut, RawGamma::Bt709),
            (RawColorSpace::CinemaGamut, RawGamma::WideDr),
            (RawColorSpace::CinemaGamut, RawGamma::Dci),
            (RawColorSpace::Bt709, RawGamma::CanonLog2),
            (RawColorSpace::Bt709, RawGamma::CanonLog3),
            (RawColorSpace::Bt709, RawGamma::Bt709),
            (RawColorSpace::Bt2020, RawGamma::CanonLog2),
            (RawColorSpace::Bt2020, RawGamma::CanonLog3),
            (RawColorSpace::Bt2020, RawGamma::Bt2020),
            (RawColorSpace::DciP3, RawGamma::CanonLog2),
            (RawColorSpace::DciP3, RawGamma::CanonLog3),
            (RawColorSpace::DciP3, RawGamma::Dci),
        ];
        for (i, (color_space, gamma)) in pairs.into_iter().enumerate() {
            for use_v2 in [None, Some(true)] {
                cases.push(Case {
                    settings: RawDevelopmentSettings {
                        color_space,
                        gamma,
                        brightness_stops: f64::from((i as i32 % 5) - 2) * 0.5,
                        ..Default::default()
                    },
                    use_v2,
                    ..Default::default()
                });
            }
        }

        let kelvins = [2000, 2222, 3000, 4000, 4500, 7500, 15000];
        let shifts = [-10.0, -2.5, 0.0, 6.0];
        let shooting = [None, Some(5500), Some(2100)];
        for i in 0..14 {
            cases.push(Case {
                settings: RawDevelopmentSettings {
                    color_space: RawColorSpace::Bt709,
                    gamma: if i % 2 == 0 { RawGamma::Bt709 } else { RawGamma::CanonLog3 },
                    white_balance: RawWhiteBalanceMode::Custom,
                    color_temperature_kelvin: kelvins[i % kelvins.len()],
                    white_balance_shift: shifts[i % shifts.len()],
                    ..Default::default()
                },
                shooting_kelvin: shooting[i % shooting.len()],
                ..Default::default()
            });
        }

        cases.push(Case {
            settings: RawDevelopmentSettings {
                color_space: RawColorSpace::Bt709,
                gamma: RawGamma::CanonLog2,
                white_balance: RawWhiteBalanceMode::Click,
                click_white_balance: Some(RawWhiteBalanceSample::new(0.5, 0.5, 0)),
                ..Default::default()
            },
            click: Some(RawWhiteBalanceGains::new(1.9, 1.0, 1.4)),
            ..Default::default()
        });
        cases.push(Case {
            settings: RawDevelopmentSettings { gamma: RawGamma::WideDr, iso_speed: Some(1600), ..Default::default() },
            shooting_iso: Some(800),
            ..Default::default()
        });
        cases.push(Case {
            settings: RawDevelopmentSettings {
                gamma: RawGamma::CanonLog3,
                iso_speed: Some(100),
                brightness_stops: 3.0,
                ..Default::default()
            },
            shooting_iso: Some(12800),
            ..Default::default()
        });
        cases.push(Case {
            settings: RawDevelopmentSettings {
                gamma: RawGamma::Dci,
                iso_speed: Some(102400),
                brightness_stops: 3.0,
                ..Default::default()
            },
            shooting_iso: Some(100),
            use_v2: Some(true),
            ..Default::default()
        });
        cases
    }

    fn expect_development(expected: &mut Expected, case: &Case, seed: u32, what: &str) {
        let development =
            RawColorDevelopment::create(&case.settings, case.shooting_iso, case.shooting_kelvin, case.click, case.use_v2).unwrap();
        let m = development.rgb_matrix();
        expected.expect_f64(&[m.m11, m.m12, m.m13, m.m21, m.m22, m.m23, m.m31, m.m32, m.m33], &format!("{what}, matrix"));
        const WIDTH: i32 = 64;
        const HEIGHT: i32 = 16;
        let mut samples = u16_words(seed, (WIDTH * HEIGHT * 3) as usize, 65535);
        // A dark quarter, so that the low end of the transfer tables is compared too.
        let quarter = samples.len() / 4;
        for sample in &mut samples[..quarter] {
            *sample >>= 6;
        }
        let mut frame: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        development.apply(&mut frame, WIDTH, HEIGHT, &CancellationToken::none()).unwrap();
        expected.expect_u8(&frame, &format!("{what}, developed frame"));
    }

    #[test]
    fn development_matches_the_oracle() {
        let Some(mut expected) = Expected::open("development.bin") else { return };
        expected.expect_f64(canon_log2_transfer(), "Canon Log 2 transfer");
        expected.expect_f64(canon_log3_transfer(), "Canon Log 3 transfer");
        expected.expect_f64(bt709_transfer(), "BT.709 transfer");
        expected.expect_f64(bt709_video_transfer(), "BT.709 video transfer");
        expected.expect_f64(dci_transfer(), "DCI transfer");
        expected.expect_f64(dci_stretched_transfer(), "DCI stretched transfer");
        expected.expect_f64(wide_dr_transfer(), "Wide DR transfer");

        let mut seed = 10000;
        for (index, case) in development_cases().iter().enumerate() {
            expect_development(&mut expected, case, seed, &format!("case {index} ({:?})", case.settings));
            seed += 1;
        }

        let samples = [
            RawWhiteBalanceSample::new(0.0, 0.0, 0),
            RawWhiteBalanceSample::new(0.5, 0.5, 0),
            RawWhiteBalanceSample::new(1.0, 1.0, 0),
            RawWhiteBalanceSample::new(0.21, 0.77, 0),
        ];
        // Full range, 12 bits, 9 bits, and too dark to measure.
        for mask in [65535, 4095, 511, 63] {
            let frame: Vec<u8> = u16_words(seed, 20 * 12 * 3, mask).iter().flat_map(|sample| sample.to_le_bytes()).collect();
            seed += 1;
            for sample in samples {
                let what = format!("measure_white_balance, mask {mask}, {sample:?}");
                match RawColorDevelopment::measure_white_balance(&frame, 20, 12, sample) {
                    Ok(gains) => expected.expect_gains(Some(gains), &what),
                    Err(DevelopmentError::Api(crate::api::Error::InvalidSettings { .. })) => expected.expect_i32(&[2], &what),
                    Err(error) => panic!("{what}: {error}"),
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn development_with_output_tables_matches_the_oracle() {
        let Some(mut expected) = Expected::open("development_lut.bin") else { return };
        let pairs = [
            (RawColorSpace::Bt709, RawGamma::Cmt709),
            (RawColorSpace::Bt709, RawGamma::Canon709),
            (RawColorSpace::Bt2020, RawGamma::Pq),
            (RawColorSpace::Bt2020, RawGamma::Hlg),
            (RawColorSpace::Bt709, RawGamma::WideDr),
            (RawColorSpace::Bt2020, RawGamma::WideDr),
        ];
        for (i, (color_space, gamma)) in pairs.into_iter().enumerate() {
            let case = Case {
                settings: RawDevelopmentSettings {
                    color_space,
                    gamma,
                    brightness_stops: f64::from(i as i32 % 3 - 1) * 0.5,
                    ..Default::default()
                },
                ..Default::default()
            };
            expect_development(&mut expected, &case, 11000 + i as u32, &format!("{color_space:?}, {gamma:?}"));
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let development = RawColorDevelopment::create(&RawDevelopmentSettings::default(), None, None, None, None).unwrap();
        let none = CancellationToken::none();
        let mut frame = vec![0_u8; 4 * 2 * 6];
        assert!(development.apply(&mut frame, 4, 2, &none).is_ok());
        assert!(matches!(development.apply(&mut frame, 0, 2, &none), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(development.apply(&mut frame, 4, -1, &none), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(development.apply(&mut frame, 4, 3, &none), Err(Error::Argument(_))));
        assert!(matches!(development.apply(&mut frame, i32::MAX, 2, &none), Err(Error::Overflow)));
        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(development.apply(&mut frame, 4, 2, &source.token()), Err(Error::Cancelled)));

        let dark = vec![0_u8; 4 * 2 * 6];
        let sample = |x: f64, y: f64| RawColorDevelopment::measure_white_balance(&dark, 4, 2, RawWhiteBalanceSample::new(x, y, 0));
        assert!(matches!(sample(0.5, 0.5), Err(DevelopmentError::Api(crate::api::Error::InvalidSettings { .. }))));
        assert!(matches!(sample(-0.1, 0.5), Err(DevelopmentError::Color(Error::ArgumentOutOfRange(_)))));
        assert!(matches!(sample(0.5, f64::INFINITY), Err(DevelopmentError::Color(Error::ArgumentOutOfRange(_)))));
    }
}
