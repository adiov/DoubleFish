//! Port of src/DoubleFish.Core/Color/RawExposure.cs.
//!
//! Splits the exposure a RAW clip is developed with (recorded range, selected ISO, brightness)
//! into the index of a transfer table and the stops that remain as linear gain.

use super::{Error, Result};
use crate::api::RawDevelopmentSettings;
use crate::support::cmath;

const LAST_RANGE_INDEX: i32 = 36;
pub(crate) const LAST_RANGE_TENTHS_PERCENT: i32 = 16000;
/// The C# default of `max_positive_range_steps` in [`split_range`].
pub(crate) const BRIGHTNESS_RANGE_STEPS_ABOVE_TWO_STOPS: i32 = 12;
const RANGE_STOP: f32 = 1.0 / 12.0;

/// `recorded_range_tenths_percent` is `None` in the C# default.
pub(crate) fn resolve_linear(
    recorded_iso: i32,
    selected_iso: Option<i32>,
    recorded_range_index: i32,
    brightness_stops: f32,
    recorded_range_tenths_percent: Option<i32>,
) -> Result<(i32, f32)> {
    Error::throw_if_negative_or_zero(recorded_iso, "recordedIso")?;
    let mut iso_stops = 0.0_f32;
    if let Some(iso) = selected_iso {
        Error::throw_if_negative_or_zero(iso, "iso")?;
        iso_stops = (nearest_iso_index(iso) - nearest_iso_index(recorded_iso)) as f32 / 3.0;
    }
    // ISO and brightness can together exceed the brightness slider's range. On
    // a linear sensor the transfer must keep advancing before the gain clips.
    let (range_index, mut residual_stops) =
        split_range(recorded_range_index, brightness_stops + iso_stops, LAST_RANGE_INDEX)?;
    // The R6 V carries recorded range beyond the final transfer table into the linear gain.
    if let Some(tenths_percent) = recorded_range_tenths_percent {
        if tenths_percent > LAST_RANGE_TENTHS_PERCENT {
            residual_stops += cmath::log2_f32(tenths_percent as f32 / LAST_RANGE_TENTHS_PERCENT as f32);
        }
    }
    Ok((range_index, residual_stops))
}

pub(crate) fn resolve_calibrated_linear(
    recorded_iso: i32,
    selected_iso: Option<i32>,
    recorded_range_index: i32,
    brightness_stops: f32,
) -> Result<(i32, f32)> {
    Error::throw_if_negative_or_zero(recorded_iso, "recordedIso")?;
    if !(0..=LAST_RANGE_INDEX).contains(&recorded_range_index) {
        return Err(Error::argument_out_of_range("recordedRangeIndex"));
    }

    let mut requested = recorded_range_index;
    if let Some(iso) = selected_iso {
        Error::throw_if_negative_or_zero(iso, "iso")?;
        // Each third-stop ISO step moves four twelfth-stop transfer tables.
        requested += 4 * (nearest_iso_index(iso) - nearest_iso_index(recorded_iso));
    }

    let range_index = requested.clamp(0, LAST_RANGE_INDEX);
    let iso_residual = (requested - range_index) as f32 / 12.0;
    split_range(range_index, brightness_stops + iso_residual, LAST_RANGE_INDEX)
}

pub(crate) fn resolve_r5c(
    recorded_iso: i32,
    selected_iso: Option<i32>,
    recorded_range_index: i32,
    base_iso: i32,
    brightness_stops: f32,
) -> Result<(i32, f32)> {
    Error::throw_if_negative_or_zero(recorded_iso, "recordedIso")?;
    if !matches!(base_iso, 800 | 3200 | 6400 | 12800) {
        return Err(Error::argument_out_of_range("baseIso"));
    }
    if !(0..=LAST_RANGE_INDEX).contains(&recorded_range_index) {
        return Err(Error::argument_out_of_range("recordedRangeIndex"));
    }
    if !brightness_stops.is_finite()
        || brightness_stops < RawDevelopmentSettings::MIN_BRIGHTNESS_STOPS as f32
        || brightness_stops > RawDevelopmentSettings::MAX_BRIGHTNESS_STOPS as f32
    {
        return Err(Error::argument_out_of_range("brightnessStops"));
    }

    let mut index = recorded_range_index;
    let mut extra = 0.0_f32;
    if let Some(iso) = selected_iso {
        Error::throw_if_negative_or_zero(iso, "iso")?;
        let mut iso_index = nearest_iso_index(iso);
        let base_index = nearest_iso_index(base_iso);
        if recorded_iso > base_iso {
            iso_index += base_index - nearest_iso_index(recorded_iso);
        }

        let requested = LAST_RANGE_INDEX + 4 * (iso_index - base_index);
        index = requested.clamp(0, LAST_RANGE_INDEX);
        extra = (requested - index) as f32 / 12.0;
    }

    split_range(index, extra + brightness_stops, BRIGHTNESS_RANGE_STEPS_ABOVE_TWO_STOPS)
}

/// `max_positive_range_steps` is [`BRIGHTNESS_RANGE_STEPS_ABOVE_TWO_STOPS`] in the C# default.
pub(crate) fn split_range(range_index: i32, total_stops: f32, max_positive_range_steps: i32) -> Result<(i32, f32)> {
    if !(0..=LAST_RANGE_INDEX).contains(&range_index) {
        return Err(Error::argument_out_of_range("rangeIndex"));
    }
    if !total_stops.is_finite() {
        return Err(Error::argument_out_of_range("totalStops"));
    }
    if (0.0..=2.0).contains(&total_stops) {
        return Ok((range_index, total_stops));
    }

    // Math.Clamp(float, float, float); the value is finite here.
    let limited = total_stops.clamp(-3.0, 2.0 + max_positive_range_steps as f32 * RANGE_STOP);
    let excess = total_stops - limited;
    if limited < 0.0 {
        for steps in 0..=LAST_RANGE_INDEX {
            let offset = steps as f32 * -RANGE_STOP;
            if round_boundary((steps + 1) as f32 * -RANGE_STOP) >= f64::from(limited)
                || f64::from(limited) > round_boundary(offset)
            {
                continue;
            }

            let next_index = (range_index - steps).max(0);
            let unabsorbed = (steps - range_index).max(0) as f32 * -RANGE_STOP;
            return Ok((next_index, excess + (limited - offset + unabsorbed)));
        }
    } else {
        for steps in 1..=max_positive_range_steps {
            let offset = (24 + steps) as f32 * RANGE_STOP;
            if round_boundary((23 + steps) as f32 * RANGE_STOP) >= f64::from(limited)
                || f64::from(limited) > round_boundary(offset)
            {
                continue;
            }

            let requested = range_index + steps;
            let next_index = requested.min(LAST_RANGE_INDEX);
            let unabsorbed = (2.0 + f64::from((requested - next_index) as f32 * RANGE_STOP)) as f32;
            return Ok((next_index, excess + (limited - offset + unabsorbed)));
        }
    }

    Err(Error::InvalidOperation("The RAW exposure does not fall within a transfer table interval.".to_string()))
}

fn round_boundary(stops: f32) -> f64 {
    (f64::from(stops) * 1000.0).round_ties_even() / 1000.0
}

pub(crate) fn nearest_iso_index(iso: i32) -> i32 {
    let choices = RawDevelopmentSettings::ISO_CHOICES;
    for index in 1..choices.len() {
        if 2 * i64::from(iso) < i64::from(choices[index - 1] + choices[index]) {
            return (index - 1) as i32;
        }
    }

    choices.len() as i32 - 1
}
