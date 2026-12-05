//! Port of src/DoubleFish.Core/Color/RawWhiteBalance.cs.
//!
//! Bayer-domain white balance sampling for the managed CRM developer.

use super::raw_color_development::{DevelopmentError, RawWhiteBalanceGains};
use super::{Error, Result};
use crate::api::{RawDevelopmentSettings, RawWhiteBalanceSample, SettingsProblem};
use crate::calibration::raw_frame_metadata::RawWhiteBalanceMetadata;
use crate::support::cmath;

const RADIUS: i32 = 10;
const SAMPLES_PER_PLANE: i32 = RADIUS * RADIUS;
const GAIN_UNIT: i32 = 1024;
const R5C_LINEAR_BLACK: i32 = 512;

/// The gains of a linear sensor for a colour temperature and a tint, between the camera's
/// daylight and tungsten whites. `None` when the setting is out of range or a white is missing.
///
/// The C# default of `sensor_tint` is `default` ([`LinearSensorTint::default`]).
pub(crate) fn from_linear_sensor_kelvin(
    metadata: &RawWhiteBalanceMetadata,
    kelvin: i32,
    shift: f64,
    sensor_tint: LinearSensorTint,
) -> Option<RawWhiteBalanceGains> {
    if !is_kelvin_and_shift_in_range(kelvin, shift)
        || metadata.daylight_red == 0
        || metadata.daylight_blue == 0
        || metadata.tungsten_red == 0
        || metadata.tungsten_blue == 0
    {
        return None;
    }

    const DAYLIGHT_MIRED: f64 = 1_000_000.0 / 5200.0;
    const TUNGSTEN_MIRED: f64 = 1_000_000.0 / 3200.0;
    let fraction = (1_000_000.0 / f64::from(kelvin) - DAYLIGHT_MIRED) / (TUNGSTEN_MIRED - DAYLIGHT_MIRED);
    let (red_tint, blue_tint) = sensor_tint.gains(fraction, shift);
    let interpolate_gain = |daylight: u16, tungsten: u16| -> f64 {
        f64::from(daylight) * cmath::pow(f64::from(tungsten) / f64::from(daylight), fraction) / f64::from(GAIN_UNIT)
    };
    Some(RawWhiteBalanceGains::new(
        interpolate_gain(metadata.daylight_red, metadata.tungsten_red) * red_tint,
        1.0,
        interpolate_gain(metadata.daylight_blue, metadata.tungsten_blue) * blue_tint,
    ))
}

fn is_kelvin_and_shift_in_range(kelvin: i32, shift: f64) -> bool {
    (RawDevelopmentSettings::MIN_COLOR_TEMPERATURE_KELVIN..=RawDevelopmentSettings::MAX_COLOR_TEMPERATURE_KELVIN).contains(&kelvin)
        && shift.is_finite()
        && shift >= f64::from(RawDevelopmentSettings::MIN_WHITE_BALANCE_SHIFT)
        && shift <= f64::from(RawDevelopmentSettings::MAX_WHITE_BALANCE_SHIFT)
}

/// The tint response of a linear sensor (`RawWhiteBalance.LinearSensorTint`): four cubic curves
/// (A, B, C, D: constant to cubic coefficient) in the mired fraction, and the (red, blue) offsets
/// of the custom Kelvin mode at the two anchors. The `Default` is the C# `default`: no tint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LinearSensorTint {
    pub(crate) positive_red: (f64, f64, f64, f64),
    pub(crate) positive_blue: (f64, f64, f64, f64),
    pub(crate) negative_red: (f64, f64, f64, f64),
    pub(crate) negative_blue: (f64, f64, f64, f64),
    /// (Red, Blue); zero in the C# default.
    pub(crate) daylight_kelvin_log_offset: (f64, f64),
    /// (Red, Blue); zero in the C# default.
    pub(crate) tungsten_kelvin_log_offset: (f64, f64),
}

impl LinearSensorTint {
    /// The C# defaults of the two offsets are (0, 0).
    pub(crate) const fn new(
        positive_red: (f64, f64, f64, f64),
        positive_blue: (f64, f64, f64, f64),
        negative_red: (f64, f64, f64, f64),
        negative_blue: (f64, f64, f64, f64),
        daylight_kelvin_log_offset: (f64, f64),
        tungsten_kelvin_log_offset: (f64, f64),
    ) -> LinearSensorTint {
        LinearSensorTint {
            positive_red,
            positive_blue,
            negative_red,
            negative_blue,
            daylight_kelvin_log_offset,
            tungsten_kelvin_log_offset,
        }
    }

    /// The (red, blue) factors of a tint `shift` at a position between the daylight (0) and the
    /// tungsten (1) white.
    pub(crate) fn gains(&self, mired_fraction: f64, shift: f64) -> (f64, f64) {
        // Tint moves in half-steps. The curves are fitted at a ten-unit shift.
        let step = f64::from((shift as f32 * 2.0_f32).floor()) / 20.0;
        let (red, blue) =
            if step < 0.0 { (self.negative_red, self.negative_blue) } else { (self.positive_red, self.positive_blue) };

        // The custom Kelvin mode can use slightly different anchors from the camera's named presets.
        let gain = |curve: (f64, f64, f64, f64), daylight_offset: f64, tungsten_offset: f64| -> f64 {
            let (a, b, c, d) = curve;
            cmath::exp(
                step * (((d * mired_fraction + c) * mired_fraction + b) * mired_fraction + a)
                    + daylight_offset
                    + mired_fraction * (tungsten_offset - daylight_offset),
            )
        };
        (
            gain(red, self.daylight_kelvin_log_offset.0, self.tungsten_kelvin_log_offset.0),
            gain(blue, self.daylight_kelvin_log_offset.1, self.tungsten_kelvin_log_offset.1),
        )
    }
}

/// Evaluates the EOS R5 C RAW Kelvin and tint model against the two camera calibration whites in
/// its timed processing packet. Returns relative multiplier values for already white-balanced
/// Bayer codes, or `None` when the setting is out of range or the packet has no usable whites.
///
/// # Panics
/// When the two slopes of the calibration whites sum to zero (the C# throws
/// `DivideByZeroException`); no recorded packet does that.
pub(crate) fn from_r5c_kelvin(metadata: &RawWhiteBalanceMetadata, kelvin: i32, shift: f64) -> Option<RawWhiteBalanceGains> {
    if !is_kelvin_and_shift_in_range(kelvin, shift) {
        return None;
    }
    let plane = KelvinPlane::create(metadata)?;
    if metadata.baked_red == 0 || metadata.baked_blue == 0 {
        return None;
    }

    const COOL_MIRED: i32 = 182;
    const WARM_MIRED: i32 = 313;
    const SHIFT_DENOMINATOR: i32 = 200;
    const HALF_STEP: i32 = SHIFT_DENOMINATOR / 2;
    let mired = 1_000_000 / kelvin;
    let along_warm = plane.warm - plane.cool;
    let along_extra_cool = plane.extra_cool - plane.cool;
    let position = rounded_signed_division((mired - COOL_MIRED).wrapping_mul(along_warm), WARM_MIRED - COOL_MIRED);
    let shift_step = (shift as f32 * 2.0_f32).floor() as i32;
    let scaled_shift = shift_step * 20;

    // The C# integers wrap; with recorded whites nothing here comes near the limits.
    let mut change;
    if position > 0 {
        let skew = if shift_step < 0 { plane.negative_warm_shift } else { plane.positive_warm_shift };
        let local = (skew.wrapping_mul(scaled_shift).wrapping_add(HALF_STEP)) / SHIFT_DENOMINATOR;
        change = (local.wrapping_mul(position).wrapping_add(along_warm / 2)) / along_warm;
        if shift_step < 0 {
            change = -change;
        }
    } else if shift_step < 0 {
        let local = (plane.negative_cool_shift.wrapping_mul(scaled_shift).wrapping_add(HALF_STEP)) / SHIFT_DENOMINATOR;
        change = ((along_extra_cool >> 1).wrapping_sub(local.wrapping_mul(position))) / along_extra_cool;
    } else {
        let local = (plane.positive_cool_shift.wrapping_mul(scaled_shift).wrapping_sub(HALF_STEP)) / SHIFT_DENOMINATOR;
        change = (local.wrapping_mul(position).wrapping_sub(along_extra_cool >> 1)) / along_extra_cool;
    }

    let tint_bias = if shift_step < 0 { -HALF_STEP } else { HALF_STEP };
    let tint = plane.tint_warm
        + ((plane.tint_warm - plane.tint_cool).wrapping_mul(scaled_shift).wrapping_add(tint_bias)) / SHIFT_DENOMINATOR;
    let slopes = plane.tint_slope + plane.locus_slope;
    let red_log =
        ((tint.wrapping_sub(plane.cool.wrapping_add(position).wrapping_add(change))).wrapping_mul(4096).wrapping_add(slopes / 2))
            / slopes;
    let blue_log = tint.wrapping_sub(scale_q12(red_log, plane.tint_slope));
    let red_gain = expand_log_gain(red_log) * GAIN_UNIT / i32::from(metadata.baked_red);
    let blue_gain = expand_log_gain(blue_log) * GAIN_UNIT / i32::from(metadata.baked_blue);
    Some(RawWhiteBalanceGains::new(f64::from(red_gain) / f64::from(GAIN_UNIT), 1.0, f64::from(blue_gain) / f64::from(GAIN_UNIT)))
}

/// Measures the selected source frame using the R5 C's recorded Bayer white and native gain
/// rounding. `active_area` is (left, top, width, height). `None` when the packet has no baked gains.
pub(crate) fn from_r5c_click(
    mosaic: &[u16],
    stride: i32,
    active_area: (i32, i32, i32, i32),
    linearization: &[u16],
    metadata: &RawWhiteBalanceMetadata,
    sample: RawWhiteBalanceSample,
) -> Result<Option<RawWhiteBalanceGains>> {
    // This worker consumes the recorded Q7 gains as Q10 factors.
    let baked_red = i32::from(metadata.baked_red) << 3;
    let baked_blue = i32::from(metadata.baked_blue) << 3;
    if baked_red == 0 || baked_blue == 0 {
        return Ok(None);
    }

    let mut means = [0_i32; 4];
    read_mean_signals(mosaic, stride, active_area, linearization, R5C_LINEAR_BLACK, sample, &mut means, true)?;
    let red = 0.max(means[0]) * GAIN_UNIT / baked_red;
    let green = (0.max(means[1]) + 0.max(means[2])) / 2;
    let blue = 0.max(means[3]) * GAIN_UNIT / baked_blue;

    let green_sum = green * 2;
    let green_squared = i64::from(green_sum) * i64::from(green_sum);

    // The native routine chooses the signed half-denominator from the truncated quotient.
    let round_ratio = |numerator: i64, denominator: i32| -> i64 {
        let half = if numerator / i64::from(denominator) > 0 { denominator / 2 } else { -denominator / 2 };
        (numerator + i64::from(half)) / i64::from(denominator)
    };
    let channel_gain = |channel: i32| -> i32 {
        let reference = if channel == 0 { i64::from(GAIN_UNIT) } else { round_ratio(green_squared, channel * 4) };
        let numerator = reference * i64::from(GAIN_UNIT * 2);
        let result = if green_sum == 0 { numerator } else { round_ratio(numerator, green_sum) };
        result.clamp(0, i64::from(u16::MAX)) as i32
    };

    let red_gain = (channel_gain(red) as f32 * GAIN_UNIT as f32 / baked_red as f32) as i32;
    let green_gain = channel_gain(green);
    let blue_gain = (channel_gain(blue) as f32 * GAIN_UNIT as f32 / baked_blue as f32) as i32;
    Ok(Some(RawWhiteBalanceGains::new(
        f64::from(red_gain) / f64::from(GAIN_UNIT),
        f64::from(green_gain) / f64::from(GAIN_UNIT),
        f64::from(blue_gain) / f64::from(GAIN_UNIT),
    )))
}

/// Measures the active image's 20x20 block at the clicked point. The four Bayer means are
/// linearized after averaging, as in reference note 07. The red position is the CFA's row-major
/// index (RGGB = 0, GRBG = 1, GBRG = 2, BGGR = 3). `active_area` is (left, top, width, height).
///
/// # Errors
/// `DevelopmentError::Api` with `InvalidSettings` when the sample is at or below sensor black.
pub(crate) fn measure_click(
    mosaic: &[u16],
    stride: i32,
    active_area: (i32, i32, i32, i32),
    red_cfa_position: i32,
    linearization: &[u16],
    black_level: i32,
    sample: RawWhiteBalanceSample,
) -> std::result::Result<RawWhiteBalanceGains, DevelopmentError> {
    if !(0..=3).contains(&red_cfa_position) {
        return Err(Error::argument_out_of_range("redCfaPosition").into());
    }

    let mut planes = [0_i32; 4];
    read_mean_signals(mosaic, stride, active_area, linearization, black_level, sample, &mut planes, false)?;
    let red = planes[red_cfa_position as usize];
    let blue = planes[(3 - red_cfa_position) as usize];
    let green = (planes[0] + planes[1] + planes[2] + planes[3] - red - blue + 1) / 2;
    if red <= 0 || green <= 0 || blue <= 0 {
        let problems = vec![SettingsProblem::error(
            "ClickWhiteBalance",
            "The selected RAW white balance sample is at or below sensor black. Choose an evenly lit neutral area.",
        )];
        return Err(crate::api::Error::invalid_settings(problems).into());
    }

    let gain = |channel: i32| -> f64 {
        f64::from(((green * GAIN_UNIT + channel / 2) / channel).min(i32::from(u16::MAX))) / f64::from(GAIN_UNIT)
    };
    Ok(RawWhiteBalanceGains::new(gain(red), 1.0, gain(blue)))
}

/// The C# default of `align_to_cfa_block` is false.
#[allow(clippy::too_many_arguments)]
fn read_mean_signals(
    mosaic: &[u16],
    stride: i32,
    active_area: (i32, i32, i32, i32),
    linearization: &[u16],
    black_level: i32,
    sample: RawWhiteBalanceSample,
    planes: &mut [i32; 4],
    align_to_cfa_block: bool,
) -> Result<()> {
    let (area_left, area_top, area_width, area_height) = active_area;
    if stride <= 0
        || mosaic.len() % stride as usize != 0
        || area_left < 0
        || area_top < 0
        || area_width < 2 * RADIUS
        || area_height < 2 * RADIUS
        || i64::from(area_left) + i64::from(area_width) > i64::from(stride)
        || i64::from(area_top) + i64::from(area_height) > (mosaic.len() / stride as usize) as i64
    {
        return Err(Error::Argument(
            "The RAW mosaic does not contain the requested active area. (Parameter 'mosaic')".to_string(),
        ));
    }
    if linearization.is_empty() || !(0..=i32::from(u16::MAX)).contains(&black_level) {
        return Err(Error::Argument(
            "Bayer color sampling requires a valid linearization table. (Parameter 'linearization')".to_string(),
        ));
    }
    if !sample.source_x.is_finite()
        || sample.source_x < 0.0
        || sample.source_x > 1.0
        || !sample.source_y.is_finite()
        || sample.source_y < 0.0
        || sample.source_y > 1.0
    {
        return Err(Error::argument_out_of_range("sample"));
    }

    let x_offset = ((sample.source_x * f64::from(area_width)) as i32 - RADIUS).clamp(0, area_width - 2 * RADIUS);
    let y_offset = ((sample.source_y * f64::from(area_height)) as i32 - RADIUS).clamp(0, area_height - 2 * RADIUS);
    let left = area_left + if align_to_cfa_block { (x_offset & !1) + (area_left & 1) } else { x_offset };
    let top = area_top + if align_to_cfa_block { (y_offset & !1) + (area_top & 1) } else { y_offset };
    planes.fill(0);
    for y in top..top + 2 * RADIUS {
        for x in left..left + 2 * RADIUS {
            let plane = ((y & 1) << 1) | (x & 1);
            planes[plane as usize] += i32::from(mosaic[y as usize * stride as usize + x as usize]);
        }
    }

    for plane in planes.iter_mut() {
        let average_code = (*plane / SAMPLES_PER_PLANE).min(linearization.len() as i32 - 1);
        *plane = i32::from(linearization[average_code as usize]) - black_level;
    }

    Ok(())
}

fn rounded_signed_division(numerator: i32, denominator: i32) -> i32 {
    (numerator + numerator.signum() * (denominator / 2)) / denominator
}

fn scale_q12(value: i32, factor: i32) -> i32 {
    value.wrapping_mul(factor).wrapping_add(2048) >> 12
}

// These reproduce the measured log and exp entries at active indices.
fn log_gain(value: i32) -> i32 {
    if (64..1024).contains(&value) {
        (1024.0 * cmath::log2(f64::from(value) / 8.0)).round_ties_even() as i32
    } else {
        0x1bff
    }
}

fn expand_log_gain(value: i32) -> i32 {
    let fraction = value & 1023;
    let whole = value >> 10;
    if whole < 3 {
        return 64;
    }
    if whole > 6 {
        return 1023;
    }

    let mantissa = (4096.0 * cmath::pow(2.0, f64::from(fraction) / 1024.0)).round_ties_even() as i32;
    (((mantissa << (whole + 3)) + 2048) >> 12).clamp(64, 1023)
}

/// The reference lines of the R5 C Kelvin model in its fixed-point logarithmic gain plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KelvinPlane {
    tint_slope: i32,
    tint_warm: i32,
    tint_cool: i32,
    locus_slope: i32,
    cool: i32,
    warm: i32,
    extra_cool: i32,
    negative_warm_shift: i32,
    positive_warm_shift: i32,
    negative_cool_shift: i32,
    positive_cool_shift: i32,
}

impl KelvinPlane {
    fn create(metadata: &RawWhiteBalanceMetadata) -> Option<KelvinPlane> {
        let daylight_red = i32::from(metadata.daylight_red);
        let daylight_blue = i32::from(metadata.daylight_blue);
        let tungsten_red = i32::from(metadata.tungsten_red);
        let tungsten_blue = i32::from(metadata.tungsten_blue);
        let red_span = daylight_red - tungsten_red;
        let blue_span = tungsten_blue - daylight_blue;
        if red_span <= 0 || blue_span <= 0 {
            return None;
        }

        let red_from_daylight = |fraction: i32| log_gain(daylight_red - segment(red_span, fraction));
        let red_from_tungsten = |fraction: i32| log_gain(tungsten_red + segment(red_span, fraction));
        let blue_from_daylight = |fraction: i32| log_gain(daylight_blue + segment(blue_span, fraction));
        let blue_from_tungsten = |fraction: i32| log_gain(tungsten_blue - segment(blue_span, fraction));

        // The R5 C model positions reference lines using measured 1/128
        // fractions between its two recorded calibration whites.
        let red_warm = red_from_daylight(93);
        let red_mid = red_from_tungsten(98);
        let red_cool = red_from_tungsten(128);
        let blue_warm = blue_from_daylight(113);
        let blue_mid = blue_from_tungsten(151);
        let blue_cool = blue_from_tungsten(125);
        let tint_slope = slope(blue_warm - blue_cool, red_cool - red_warm);
        let locus_slope = slope(blue_cool - blue_mid, red_cool - red_mid);
        let intercept = |red: i32, blue: i32| blue - scale_q12(red, locus_slope);
        let cool = intercept(red_cool, blue_cool);
        let warm = intercept(red_warm, blue_warm);
        let extra_cool = intercept(red_from_tungsten(209), blue_from_tungsten(158));
        if warm <= cool || extra_cool == cool {
            return None;
        }

        Some(KelvinPlane {
            tint_slope,
            tint_warm: scale_q12(red_cool, tint_slope) + blue_cool,
            tint_cool: scale_q12(red_mid, tint_slope) + blue_mid,
            locus_slope,
            cool,
            warm,
            extra_cool,
            negative_warm_shift: 0.min(intercept(red_from_daylight(116), blue_from_tungsten(98)) - warm),
            positive_warm_shift: 0.max(intercept(red_from_daylight(35), blue_from_daylight(180)) - warm),
            negative_cool_shift: 0.max(intercept(red_from_tungsten(135), blue_from_tungsten(184)) - extra_cool),
            positive_cool_shift: 0.min(intercept(red_from_tungsten(259), blue_from_tungsten(147)) - extra_cool),
        })
    }
}

fn segment(span: i32, fraction: i32) -> i32 {
    (span * fraction + 64) >> 7
}

fn slope(blue: i32, red: i32) -> i32 {
    if red > 0 && blue > 0 {
        ((blue * 4096 + red / 2) / red).min(i32::from(u16::MAX))
    } else {
        i32::from(u16::MAX)
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::calibration::raw_calibration_tables::RawCalibrationTables;
    use crate::calibration::raw_camera_profile::RawCameraProfile;
    use crate::color::hq_frame_developer::oracle_support::{tables, Expected};
    use crate::color::quick_demosaic::oracle_support::u16_words;

    /// `RawCameraProfile.WhiteBalanceTint` of the EOS R5 Mark II, R5, R6 Mark III and R6 V, and
    /// the C# `default`.
    fn tints() -> [LinearSensorTint; 5] {
        let of_camera = |model: u32| {
            // A maker note with the camera model only, as `ReadLinearProfile` of RawCameraProfileTests.cs builds it.
            let mut data: [u8; 26] = [73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            data[18..22].copy_from_slice(&model.to_le_bytes());
            RawCameraProfile::from_maker_note(&data).expect("a camera profile").white_balance_tint
        };
        [of_camera(0x8000_0496), of_camera(0x8000_0421), of_camera(0x8000_0518), of_camera(0x8000_0517), LinearSensorTint::default()]
    }

    /// `new RawWhiteBalanceMetadata(...)`, in the order of the C# record's parameters.
    fn white(values: [u16; 8]) -> RawWhiteBalanceMetadata {
        let [current_red, current_blue, baked_red, baked_blue, tungsten_red, tungsten_blue, daylight_red, daylight_blue] = values;
        RawWhiteBalanceMetadata {
            current_red,
            current_blue,
            baked_red,
            baked_blue,
            tungsten_red,
            tungsten_blue,
            daylight_red,
            daylight_blue,
        }
    }

    #[test]
    fn white_balances_match_the_oracle() {
        let Some(mut expected) = Expected::open("white_balance.bin") else { return };
        let linear_whites = [
            white([1336, 2738, 1024, 1024, 1336, 2738, 1913, 1786]),
            white([2000, 1350, 1024, 1024, 1300, 2500, 2000, 1500]),
            white([240, 237, 240, 237, 139, 397, 239, 235]),
            white([1, 1, 1, 1, 0, 5, 5, 5]),
        ];
        let kelvins = [1999, 2000, 2500, 3200, 3650, 4300, 5200, 5700, 6500, 8000, 10000, 15000, 15001];
        let shifts = [-10.5, -10.0, -7.3, -3.1, -0.5, -0.3, 0.0, 0.3, 0.49, 0.5, 1.3, 7.7, 10.0, f64::NAN];
        for (index, tint) in tints().into_iter().enumerate() {
            for metadata in &linear_whites {
                for kelvin in kelvins {
                    for shift in shifts {
                        expected.expect_gains(
                            from_linear_sensor_kelvin(metadata, kelvin, shift, tint),
                            &format!("from_linear_sensor_kelvin, tint {index}, {metadata:?}, {kelvin} K, shift {shift}"),
                        );
                    }
                }
            }

            for fraction in [-0.5, 0.0, 0.3, 1.0, 1.7] {
                for shift in shifts {
                    if shift.is_nan() {
                        continue;
                    }
                    let (red, blue) = tint.gains(fraction, shift);
                    expected.expect_f64(&[red, blue], &format!("tint {index} gains, fraction {fraction}, shift {shift}"));
                }
            }
        }

        let r5c_whites = [
            white([240, 237, 240, 237, 139, 397, 239, 235]),
            white([250, 230, 245, 233, 150, 380, 260, 220]),
            white([240, 237, 240, 237, 239, 397, 139, 235]),
            white([300, 300, 0, 237, 139, 397, 239, 235]),
            white([512, 512, 300, 280, 100, 800, 400, 300]),
            white([240, 237, 240, 237, 90, 600, 700, 100]),
        ];
        for metadata in &r5c_whites {
            let mut kelvin = 1950;
            while kelvin <= 15050 {
                for step in 0..=60 {
                    let shift = -10.5 + f64::from(step) * 0.35;
                    expected.expect_gains(
                        from_r5c_kelvin(metadata, kelvin, shift),
                        &format!("from_r5c_kelvin, {metadata:?}, {kelvin} K, shift {shift}"),
                    );
                }
                kelvin += 97;
            }
        }

        let mut seed = 9000;
        let samples = [
            RawWhiteBalanceSample::new(0.0, 0.0, 0),
            RawWhiteBalanceSample::new(0.5, 0.5, 0),
            RawWhiteBalanceSample::new(1.0, 1.0, 0),
            RawWhiteBalanceSample::new(0.37, 0.81, 0),
        ];
        let click_whites = [white([240, 237, 240, 237, 0, 0, 0, 0]), white([300, 280, 256, 200, 0, 0, 0, 0])];
        const STRIDE: usize = 40;
        const MOSAIC_ROWS: usize = 36;
        for mosaic_index in 0..6 {
            // Each Bayer plane has its own level; the last mosaic is below black.
            let bases = u16_words(seed, 4, 2047);
            let noise = u16_words(seed + 1, STRIDE * MOSAIC_ROWS, 63);
            seed += 2;
            let mut mosaic = vec![0_u16; STRIDE * MOSAIC_ROWS];
            for y in 0..MOSAIC_ROWS {
                for x in 0..STRIDE {
                    let level = if mosaic_index == 5 { 60 } else { 500 + bases[((y & 1) << 1) | (x & 1)] };
                    mosaic[y * STRIDE + x] = level + noise[y * STRIDE + x];
                }
            }

            for full_frame in [true, false] {
                for metadata in &click_whites {
                    for sample in samples {
                        let gains = from_r5c_click(
                            &mosaic,
                            STRIDE as i32,
                            (2, 3, 36, 30),
                            RawCalibrationTables::r5c_click_response(full_frame),
                            metadata,
                            sample,
                        )
                        .unwrap();
                        expected.expect_gains(gains, &format!("from_r5c_click, mosaic {mosaic_index}, {metadata:?}, {sample:?}"));
                    }
                }
            }

            for red_position in 0..4 {
                for sample in samples {
                    let what = format!("measure_click, mosaic {mosaic_index}, red at {red_position}, {sample:?}");
                    match measure_click(&mosaic, STRIDE as i32, (3, 2, 35, 33), red_position, tables(0).forward(), 512, sample) {
                        Ok(gains) => expected.expect_gains(Some(gains), &what),
                        Err(DevelopmentError::Api(crate::api::Error::InvalidSettings { .. })) => expected.expect_i32(&[2], &what),
                        Err(error) => panic!("{what}: {error}"),
                    }
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let mosaic = vec![600_u16; 40 * 36];
        let linear = tables(0).forward();
        let centre = RawWhiteBalanceSample::new(0.5, 0.5, 0);
        let metadata = white([240, 237, 240, 237, 0, 0, 0, 0]);
        let click = |stride: i32, area: (i32, i32, i32, i32), linearization: &[u16], sample: RawWhiteBalanceSample| {
            from_r5c_click(&mosaic, stride, area, linearization, &metadata, sample)
        };
        assert!(click(40, (2, 3, 36, 30), linear, centre).unwrap().is_some());
        assert!(matches!(click(41, (2, 3, 36, 30), linear, centre), Err(Error::Argument(_))));
        assert!(matches!(click(40, (2, 3, 39, 30), linear, centre), Err(Error::Argument(_))));
        assert!(matches!(click(40, (2, 3, 19, 30), linear, centre), Err(Error::Argument(_))));
        assert!(matches!(click(40, (2, 3, 36, 30), &[], centre), Err(Error::Argument(_))));
        assert!(matches!(
            click(40, (2, 3, 36, 30), linear, RawWhiteBalanceSample::new(1.5, 0.5, 0)),
            Err(Error::ArgumentOutOfRange(_))
        ));
        assert!(matches!(
            click(40, (2, 3, 36, 30), linear, RawWhiteBalanceSample::new(0.5, f64::NAN, 0)),
            Err(Error::ArgumentOutOfRange(_))
        ));
        assert!(from_r5c_click(&mosaic, 40, (2, 3, 36, 30), linear, &white([1, 1, 0, 1, 0, 0, 0, 0]), centre).unwrap().is_none());

        assert!(matches!(
            measure_click(&mosaic, 40, (2, 3, 36, 30), 4, linear, 512, centre),
            Err(DevelopmentError::Color(Error::ArgumentOutOfRange(_)))
        ));
        assert!(matches!(
            measure_click(&mosaic, 40, (2, 3, 36, 30), 0, linear, 65536, centre),
            Err(DevelopmentError::Color(Error::Argument(_)))
        ));
    }
}
