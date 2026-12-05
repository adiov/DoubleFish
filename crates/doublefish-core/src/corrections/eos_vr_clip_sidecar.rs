//! Port of src/DoubleFish.Core/Corrections/EosVrClipSidecar.cs.
//!
//! Reads clip settings stored alongside a recording by EOS VR Utility.

use std::io::Read;

use super::StabilizationStrength;
use crate::api::{
    LensMaskMode, MediaInfo, RawColorSpace, RawDevelopmentCapabilities, RawDevelopmentSettings, RawGamma,
    RawWhiteBalanceMode, RawWhiteBalanceSample, Rotation, TheaterCrop, Timecode, TrimRange, VideoOutputLayout,
};
use crate::support::dotnet_text;
use crate::support::dotnet_xml::XElement;
use crate::timing::timecode_counting::TimecodeCounting;
use crate::TimeSpan;

const MAXIMUM_SIDECAR_BYTES: u64 = 128 * 1024;

/// `EosVrClipSidecar.ReadConfigurationAsync`: the `Configuration` element of the clip information
/// file `source_path` + ".XML". `None` when the file is missing, unreadable, larger than 128 KB or
/// not a well-formed document without a DTD (the C# catches `IOException`,
/// `UnauthorizedAccessException` and `XmlException`), and when it has no such element.
///
/// The C# passes a cancellation token to the asynchronous load. The blocking read of at most
/// 128 KB has no point at which to stop, so the callers check their token before the call.
pub fn read_configuration(source_path: &str) -> Option<XElement> {
    let file = std::fs::File::open(format!("{source_path}.XML")).ok()?;
    if file.metadata().ok()?.len() > MAXIMUM_SIDECAR_BYTES {
        return None;
    }

    // One byte more than allowed, so that a file that grew after the size was read is refused as
    // the reader's `MaxCharactersInDocument` refuses it.
    let mut bytes = Vec::new();
    file.take(MAXIMUM_SIDECAR_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAXIMUM_SIDECAR_BYTES {
        return None;
    }

    let root = XElement::load(&bytes).ok()?;
    // `document.Element("VideoClip")`: the root element, when it has this name and no namespace.
    if root.local_name != "VideoClip" || !root.namespace_name.is_empty() {
        return None;
    }

    root.element("Configuration").cloned()
}

pub fn read_trim(configuration: Option<&XElement>, source: &MediaInfo) -> Option<TrimRange> {
    let reported_count = match source.reported_video_frame_count {
        Some(recorded) => i64::from(recorded),
        None => source.estimated_frame_count(),
    };
    let configuration = configuration?;
    if source.is_still_image {
        return None;
    }

    let clip_start = source.start_timecode?;
    let counting = TimecodeCounting::for_rate(source.frame_rate, clip_start.is_drop_frame())?;
    let start_label = counting.try_get_frame_number(clip_start)?;
    let count = read_text(Some(configuration), "TotalFrames").as_deref().and_then(try_parse_digits_i64)?;
    if count <= 0 || count != reported_count || count > counting.frames_per_day() {
        return None;
    }

    let try_read_index = |name: &str| -> Option<i64> {
        // The sidecar often writes colons for both timecode modes. The clip supplies the mode.
        let label = Timecode::try_parse(read_text(Some(configuration), name).as_deref()?)?;
        let point = counting.try_get_frame_number(label)?;
        let index = (point - start_label + counting.frames_per_day()) % counting.frames_per_day();
        (index < count).then_some(index)
    };
    let first = try_read_index("InPoint")?;
    let last = try_read_index("OutPoint")?;
    if first > last {
        return None;
    }

    let frame_time = |frame: i64| TimeSpan::from_seconds(frame as f64 / source.frame_rate_fps());
    // Canon includes the selected out picture. DoubleFish stores the boundary after it.
    Some(TrimRange::new(
        if first == 0 { None } else { Some(frame_time(first)) },
        if last == count - 1 { None } else { Some(frame_time(last + 1)) },
    ))
}

/// The saved masks as (VR, Theater).
pub fn read_lens_masks(configuration: Option<&XElement>) -> (Option<LensMaskMode>, Option<LensMaskMode>) {
    match configuration {
        None => (None, None),
        Some(configuration) => (read_mask(configuration, "LensMask"), read_mask(configuration, "LensMask3DSBS")),
    }
}

/// The saved automatic horizon switches as (tilt, roll).
pub fn read_automatic_horizon(configuration: Option<&XElement>) -> (Option<bool>, Option<bool>) {
    let horizon = configuration.and_then(|configuration| configuration.element("HorizontalCorrection"));
    (read_switch(horizon, "Tilt"), read_switch(horizon, "Roll"))
}

pub fn read_manual_horizon(configuration: Option<&XElement>) -> Option<Rotation> {
    let manual = configuration.and_then(|configuration| configuration.element("ManualHorizontalCorrection"));
    let pan = read_integer(manual, "Pan", -1800, 1800)?;
    let tilt = read_integer(manual, "Tilt", -900, 900)?;
    let roll = read_integer(manual, "Roll", -1800, 1800)?;

    // The sidecar stores tenths of a degree. Canon's Pan uses the opposite yaw sign.
    Some(Rotation::new(f64::from(-pan) / 10.0, f64::from(tilt) / 10.0, f64::from(roll) / 10.0))
}

/// The saved export format as (layout, crop).
pub fn read_video_layout(configuration: Option<&XElement>) -> (Option<VideoOutputLayout>, Option<TheaterCrop>) {
    let layout = match read_text(configuration, "ExportFormat").as_deref() {
        Some("VR") => Some(VideoOutputLayout::Stereo180),
        Some("3DSBS") => Some(VideoOutputLayout::StereoTheater),
        _ => None,
    };
    let crop = match read_text(configuration, "Crop").as_deref() {
        Some("16_9") => Some(TheaterCrop::Wide),
        Some("8_9") => Some(TheaterCrop::Tall),
        Some("None") => Some(TheaterCrop::Uncropped),
        _ => None,
    };
    (layout, crop)
}

pub fn read_stabilization_strength(configuration: Option<&XElement>) -> Option<StabilizationStrength> {
    let stabilization = configuration.and_then(|configuration| configuration.element("ImageStabilization"));
    if read_switch(stabilization, "Status") != Some(true) || read_text(stabilization, "Mode2").as_deref() != Some("1") {
        return None;
    }

    match read_text(stabilization, "Mode").as_deref() {
        Some("2") => Some(StabilizationStrength::Standard),
        Some("1") => Some(StabilizationStrength::PrioritizeStability),
        _ => None,
    }
}

pub fn read_raw_development(
    configuration: Option<&XElement>,
    source: &MediaInfo,
    defaults: &RawDevelopmentSettings,
    capabilities: RawDevelopmentCapabilities,
) -> Option<RawDevelopmentSettings> {
    if !capabilities.available {
        return None;
    }

    let raw = configuration?.element("RAWDevParams")?;
    let raw = Some(raw);

    let space = match read_text(raw, "ColorSpace").as_deref() {
        Some("CinemaGamut") => RawColorSpace::CinemaGamut,
        Some("BT709" | "BT.709") => RawColorSpace::Bt709,
        Some("BT2020" | "BT.2020") => RawColorSpace::Bt2020,
        Some("DCIP3" | "DCI-P3") => RawColorSpace::DciP3,
        _ => defaults.color_space,
    };
    let mut gamma = match read_text(raw, "Gamma").as_deref() {
        Some("CanonLog2") => RawGamma::CanonLog2,
        Some("CanonLog3") => RawGamma::CanonLog3,
        Some("WideDR") => RawGamma::WideDr,
        Some("BT709" | "BT.709") => RawGamma::Bt709,
        Some("BT2020" | "BT.2020") => RawGamma::Bt2020,
        Some("DCI") => RawGamma::Dci,
        Some("PQ") => RawGamma::Pq,
        Some("HLG") => RawGamma::Hlg,
        Some("CMT 709" | "CMT709") => RawGamma::Cmt709,
        Some("Canon 709" | "Canon709") => RawGamma::Canon709,
        _ => defaults.gamma,
    };
    if !RawDevelopmentSettings::is_gamma_available(space, gamma) || (gamma == RawGamma::WideDr && !capabilities.wide_dr) {
        gamma = RawDevelopmentSettings::get_gamma_choices(space)[0];
    }

    let temperature = read_integer(
        raw,
        "ColorTemperature",
        RawDevelopmentSettings::MIN_COLOR_TEMPERATURE_KELVIN,
        RawDevelopmentSettings::MAX_COLOR_TEMPERATURE_KELVIN,
    );
    let white_balance = read_text(raw, "WBSetting");
    let custom_white = white_balance.as_deref() == Some("Custom") && temperature.is_some();
    let sample = if capabilities.click_white_balance && white_balance.as_deref() == Some("ClickWB") {
        read_white_sample(raw.and_then(|raw| raw.element("ClickWB")), source)
    } else {
        None
    };
    let iso = read_integer(raw, "ISOSpeed", 100, 102400);
    let detail = raw.and_then(|raw| raw.element("Sharpness2"));
    Some(RawDevelopmentSettings {
        color_space: space,
        gamma,
        white_balance: if sample.is_some() {
            RawWhiteBalanceMode::Click
        } else if custom_white {
            RawWhiteBalanceMode::Custom
        } else {
            defaults.white_balance
        },
        color_temperature_kelvin: if custom_white { temperature.unwrap_or_default() } else { defaults.color_temperature_kelvin },
        white_balance_shift: if custom_white {
            read_number(
                raw,
                "WBShift",
                f64::from(RawDevelopmentSettings::MIN_WHITE_BALANCE_SHIFT),
                f64::from(RawDevelopmentSettings::MAX_WHITE_BALANCE_SHIFT),
            )
            .unwrap_or(defaults.white_balance_shift)
        } else {
            defaults.white_balance_shift
        },
        click_white_balance: sample.or(defaults.click_white_balance),
        iso_speed: match iso {
            Some(speed)
                if capabilities.custom_iso
                    && read_text(raw, "ISOSetting").as_deref() == Some("Custom")
                    && RawDevelopmentSettings::ISO_CHOICES.contains(&speed) =>
            {
                Some(speed)
            }
            _ => defaults.iso_speed,
        },
        brightness_stops: read_number(
            raw,
            "Exposure",
            f64::from(RawDevelopmentSettings::MIN_BRIGHTNESS_STOPS),
            f64::from(RawDevelopmentSettings::MAX_BRIGHTNESS_STOPS),
        )
        .unwrap_or(defaults.brightness_stops),
        sharpness_enabled: capabilities.sharpness && read_switch(detail, "Status").unwrap_or(defaults.sharpness_enabled),
        sharpness_strength: read_integer(detail, "Strength", 0, RawDevelopmentSettings::MAX_SHARPNESS_STRENGTH)
            .unwrap_or(defaults.sharpness_strength),
        sharpness_fineness: read_integer(detail, "Fineness", 0, RawDevelopmentSettings::MAX_SHARPNESS_FINENESS)
            .unwrap_or(defaults.sharpness_fineness),
        sharpness_threshold: read_integer(detail, "Threshold", 0, RawDevelopmentSettings::MAX_SHARPNESS_THRESHOLD)
            .unwrap_or(defaults.sharpness_threshold),
        noise_reduction: if capabilities.noise_reduction {
            read_integer(raw, "Noise", 0, RawDevelopmentSettings::MAX_NOISE_REDUCTION).unwrap_or(defaults.noise_reduction)
        } else {
            0
        },
        correct_chromatic_aberration: capabilities.chromatic_aberration
            && read_switch(raw, "ChromaticAberration").unwrap_or(defaults.correct_chromatic_aberration),
        correct_peripheral_illumination: capabilities.peripheral_illumination
            && read_switch(raw, "PeripheralIllumination").unwrap_or(defaults.correct_peripheral_illumination),
        ..defaults.clone()
    })
}

fn read_white_sample(element: Option<&XElement>, source: &MediaInfo) -> Option<RawWhiteBalanceSample> {
    let frames = match source.reported_video_frame_count {
        Some(count) => i64::from(count),
        None => source.estimated_frame_count(),
    };
    let x = read_integer(element, "X", 0, source.width - 1)?;
    let y = read_integer(element, "Y", 0, source.height - 1)?;
    let frame = read_integer(element, "Frame", 0, i32::MAX)?;
    if i64::from(frame) >= frames {
        return None;
    }

    Some(RawWhiteBalanceSample::new(
        (f64::from(x) + 0.5) / f64::from(source.width),
        (f64::from(y) + 0.5) / f64::from(source.height),
        i64::from(frame),
    ))
}

fn read_mask(configuration: &XElement, name: &str) -> Option<LensMaskMode> {
    match read_switch(Some(configuration), name) {
        Some(true) => Some(LensMaskMode::Feathered),
        Some(false) => Some(LensMaskMode::HardEdge),
        None => None,
    }
}

fn read_switch(element: Option<&XElement>, name: &str) -> Option<bool> {
    match read_text(element, name).as_deref() {
        Some("ON") => Some(true),
        Some("OFF") => Some(false),
        _ => None,
    }
}

fn read_integer(element: Option<&XElement>, name: &str, minimum: i32, maximum: i32) -> Option<i32> {
    let value = try_parse_i32(&read_text(element, name)?)?;
    (value >= minimum && value <= maximum).then_some(value)
}

fn read_number(element: Option<&XElement>, name: &str, minimum: f64, maximum: f64) -> Option<f64> {
    let value = try_parse_double(&read_text(element, name)?)?;
    (value >= minimum && value <= maximum).then_some(value)
}

/// `element?.Element(name)?.Value.Trim()`.
pub(crate) fn read_text(element: Option<&XElement>, name: &str) -> Option<String> {
    Some(dotnet_text::trim(&element?.element(name)?.value()).to_owned())
}

/// `int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out value)`.
pub(crate) fn try_parse_i32(text: &str) -> Option<i32> {
    i32::try_from(dotnet_text::try_parse_i64(text)?).ok()
}

/// `long.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value)`: ASCII digits
/// only, no sign, no spaces.
fn try_parse_digits_i64(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    let mut value: i64 = 0;
    for byte in text.bytes() {
        value = value.checked_mul(10)?.checked_add(i64::from(byte - b'0'))?;
    }

    Some(value)
}

/// `double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value)`: optional
/// white space on both sides, an optional sign, digits with an optional decimal point, an optional
/// exponent; or one of the names `Infinity`, `-Infinity` and `NaN` (in any letter case, also with
/// a sign), which give values that are not finite. .NET rounds a decimal text to the nearest
/// double, as Rust's parser does, and gives infinity for a number beyond the range.
pub(crate) fn try_parse_double(text: &str) -> Option<f64> {
    fn is_number_white_space(character: char) -> bool {
        matches!(character, '\u{09}'..='\u{0d}' | ' ')
    }

    let number = text.trim_end_matches('\0').trim_matches(is_number_white_space);
    let bytes = number.as_bytes();
    let mut position = 0;
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        position += 1;
    }

    let digits_start = position;
    while bytes.get(position).is_some_and(u8::is_ascii_digit) {
        position += 1;
    }

    let mut digit_count = position - digits_start;
    if bytes.get(position) == Some(&b'.') {
        position += 1;
        let fraction_start = position;
        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            position += 1;
        }

        digit_count += position - fraction_start;
    }

    if digit_count > 0 {
        if matches!(bytes.get(position), Some(b'e' | b'E')) {
            let mut exponent = position + 1;
            if matches!(bytes.get(exponent), Some(b'+' | b'-')) {
                exponent += 1;
            }

            let exponent_digits = exponent;
            while bytes.get(exponent).is_some_and(u8::is_ascii_digit) {
                exponent += 1;
            }

            // An exponent letter without digits is not part of the number, so the text is refused below.
            if exponent > exponent_digits {
                position = exponent;
            }
        }

        if position == bytes.len() {
            // Rust wants a digit on both sides of nothing: "5." and ".5" parse, as does "+5".
            return number.parse::<f64>().ok();
        }
    }

    // What is not a number may be one of the three names.
    let name = dotnet_text::trim(text);
    let is = |symbol: &str| dotnet_text::equals_ordinal_ignore_case(name, symbol);
    if is("Infinity") || is("+Infinity") {
        Some(f64::INFINITY)
    } else if is("-Infinity") {
        Some(f64::NEG_INFINITY)
    } else if is("NaN") || is("+NaN") || is("-NaN") {
        Some(f64::NAN)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Not from the C# tests: the texts .NET 10 accepts and refuses for `NumberStyles.Float`.
    #[test]
    fn doubles_parse_like_dotnet() {
        for (text, expected) in [
            ("50000", 50000.0),
            (" -1.3\t", -1.3),
            ("+.5", 0.5),
            ("5.", 5.0),
            ("1e3", 1000.0),
            ("1E-2", 0.01),
            ("-100000.000", -100000.0),
            ("1e400", f64::INFINITY),
        ] {
            assert_eq!(Some(expected), try_parse_double(text), "{text}");
        }

        for text in ["", " ", ".", "+", "1e", "1,5", "0x10", "1 2", "- 1", "inf", "infinity2", "(1)", "1f"] {
            assert_eq!(None, try_parse_double(text), "{text}");
        }

        assert_eq!(Some(f64::INFINITY), try_parse_double("Infinity"));
        assert_eq!(Some(f64::NEG_INFINITY), try_parse_double(" -infinity "));
        assert!(try_parse_double("NaN").is_some_and(f64::is_nan));
    }
}
