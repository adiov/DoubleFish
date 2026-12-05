//! Port of src/DoubleFish.Cli/Commands/RawOptions.cs: RAW development options shared by
//! conversion and preview.

use doublefish_core::api::{
    Error as ApiError, MediaInfo, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode,
    RawWhiteBalanceSample,
};
use doublefish_core::ffmpeg::preview_renderer;

use crate::command_line::{value_parsers, ParsedArguments};
use crate::{CliError, Result};

const SPACE: &str = "--raw-space";
const GAMMA: &str = "--raw-gamma";
const BRIGHTNESS: &str = "--raw-brightness";
const ISO: &str = "--raw-iso";
const TEMPERATURE: &str = "--raw-temperature";
const TINT: &str = "--raw-wb-shift";
const WHITE_POINT: &str = "--raw-white-point";
const SHARPEN: &str = "--raw-sharpness";
const DENOISE: &str = "--raw-noise-reduction";
const CORRECT_ABERRATION: &str = "--raw-chromatic-aberration";
const CORRECT_ILLUMINATION: &str = "--raw-peripheral-illumination";

/// The RAW options that take a value.
pub const VALUE_OPTION_NAMES: [&str; 9] =
    [SPACE, GAMMA, BRIGHTNESS, ISO, TEMPERATURE, TINT, WHITE_POINT, SHARPEN, DENOISE];

/// The RAW options that take no value.
pub const FLAG_NAMES: [&str; 2] = [CORRECT_ABERRATION, CORRECT_ILLUMINATION];

/// True when the command line carries any RAW development option.
pub fn has_options(arguments: &ParsedArguments) -> bool {
    VALUE_OPTION_NAMES.iter().any(|option| arguments.get_value(option).is_some())
        || FLAG_NAMES.iter().any(|flag| arguments.has_flag(flag))
}

/// The RAW development settings of the command line, or `None` when it carries no RAW option.
///
/// # Errors
/// [`CliError::Usage`] for an unreadable value or a RAW option on a clip that is not Cinema RAW
/// Light; [`CliError::InvalidSettings`] for values outside their range.
pub fn read(arguments: &ParsedArguments, source: &MediaInfo) -> Result<Option<RawDevelopmentSettings>> {
    if !has_options(arguments) {
        return Ok(None);
    }

    if !preview_renderer::is_cinema_raw(source) {
        return Err(CliError::usage("RAW development options require a Cinema RAW Light (.CRM) clip."));
    }

    let optional_integer = |option: &str| -> Result<Option<i32>> {
        arguments.get_value(option).map(|text| value_parsers::parse_integer(option, text)).transpose()
    };
    let optional_number = |option: &str| -> Result<Option<f64>> {
        arguments.get_value(option).map(|text| value_parsers::parse_number(option, text)).transpose()
    };

    let temperature = optional_integer(TEMPERATURE)?;
    let tint = optional_number(TINT)?;
    let point_text = arguments.get_value(WHITE_POINT);
    if point_text.is_some() && (temperature.is_some() || tint.is_some()) {
        return Err(CliError::usage(format!("{WHITE_POINT} cannot be combined with {TEMPERATURE} or {TINT}.")));
    }

    let mut settings = RawDevelopmentSettings::default();
    settings.color_space = read_space(arguments.get_value(SPACE))?;
    settings.gamma = read_gamma(arguments.get_value(GAMMA))?;
    settings.brightness_stops = optional_number(BRIGHTNESS)?.unwrap_or(0.0);
    settings.iso_speed = optional_integer(ISO)?;
    settings.noise_reduction = optional_integer(DENOISE)?.unwrap_or(0);
    settings.correct_chromatic_aberration = arguments.has_flag(CORRECT_ABERRATION);
    settings.correct_peripheral_illumination = arguments.has_flag(CORRECT_ILLUMINATION);

    if let Some(point_text) = point_text {
        let point = split_triple(WHITE_POINT, point_text, "x,y,frame")?;
        settings.white_balance = RawWhiteBalanceMode::Click;
        settings.click_white_balance = Some(RawWhiteBalanceSample::new(
            value_parsers::parse_number(WHITE_POINT, point[0])?,
            value_parsers::parse_number(WHITE_POINT, point[1])?,
            i64::from(value_parsers::parse_integer(WHITE_POINT, point[2])?),
        ));
    } else if temperature.is_some() || tint.is_some() {
        settings.white_balance = RawWhiteBalanceMode::Custom;
        settings.color_temperature_kelvin =
            temperature.or(source.raw_shooting_color_temperature_kelvin).unwrap_or(settings.color_temperature_kelvin);
        settings.white_balance_shift = tint.unwrap_or(0.0);
    }

    if let Some(sharpening) = arguments.get_value(SHARPEN) {
        let parameters = split_triple(SHARPEN, sharpening, "strength,fineness,threshold")?;
        settings.sharpness_enabled = true;
        settings.sharpness_strength = value_parsers::parse_integer(SHARPEN, parameters[0])?;
        settings.sharpness_fineness = value_parsers::parse_integer(SHARPEN, parameters[1])?;
        settings.sharpness_threshold = value_parsers::parse_integer(SHARPEN, parameters[2])?;
    }

    ApiError::throw_if_any_error(&settings.validate())?;
    Ok(Some(settings))
}

fn split_triple<'text>(option: &str, text: &'text str, format: &str) -> Result<[&'text str; 3]> {
    let parts: Vec<&str> = text.split(',').collect();
    <[&str; 3]>::try_from(parts).map_err(|_| CliError::usage(format!("{option} expects {format}.")))
}

fn read_space(name: Option<&str>) -> Result<RawColorSpace> {
    match name.map(str::to_lowercase).as_deref() {
        None | Some("cinema-gamut") => Ok(RawColorSpace::CinemaGamut),
        Some("bt709") => Ok(RawColorSpace::Bt709),
        Some("bt2020") => Ok(RawColorSpace::Bt2020),
        Some("dci-p3") => Ok(RawColorSpace::DciP3),
        Some(_) => Err(CliError::usage(format!("{SPACE} must be cinema-gamut, bt709, bt2020, or dci-p3."))),
    }
}

fn read_gamma(name: Option<&str>) -> Result<RawGamma> {
    match name.map(str::to_lowercase).as_deref() {
        None | Some("clog2") => Ok(RawGamma::CanonLog2),
        Some("clog3") => Ok(RawGamma::CanonLog3),
        Some("wide-dr") => Ok(RawGamma::WideDr),
        Some("bt709") => Ok(RawGamma::Bt709),
        Some("dci") => Ok(RawGamma::Dci),
        Some("bt2020") => Ok(RawGamma::Bt2020),
        Some("pq") => Ok(RawGamma::Pq),
        Some("hlg") => Ok(RawGamma::Hlg),
        Some("cmt709") => Ok(RawGamma::Cmt709),
        Some("camera709" | "canon709") => Ok(RawGamma::Canon709),
        Some(_) => Err(CliError::usage(format!(
            "{GAMMA} must be clog2, clog3, wide-dr, bt709, dci, bt2020, pq, hlg, cmt709, or camera709."
        ))),
    }
}
